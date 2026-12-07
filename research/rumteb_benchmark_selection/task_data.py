"""Pinned inputs of the four Russian MTEB protocols and their joint split."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile

from filelock import FileLock
import pyarrow.parquet as parquet


MODULE = Path(__file__).resolve().parent
SOURCES = json.loads((MODULE / "data/task_sources.json").read_bytes())
RULE = "rumteb-task-data-v1"
PROMPT = "Given a question, retrieve Wikipedia passages that answer the question"


def _sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def _check_source(path, info):
    if path.stat().st_size != info["bytes"]:
        raise ValueError(f"Wrong input size: {path}")
    checksum = _sha(path)
    if "sha256" in info:
        if checksum != info["sha256"]:
            raise ValueError(f"Wrong SHA-256: {path}")
    else:
        h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode("ascii"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != info["git_blob_sha1"]:
            raise ValueError(f"Wrong public Git blob ID: {path}")
    return checksum


def fetch(work):
    """Get only Russian source files. Integrity is checked again on offline replay."""
    base = Path(work) / "sources"
    base.mkdir(parents=True, exist_ok=True)
    def get(item):
        name, spec, role, info = item
        target = base / spec["revision"] / info["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            try:
                return name, role, _check_source(target, info)
            except ValueError:
                pass
        url = f"https://huggingface.co/datasets/{spec['repository']}/resolve/{spec['revision']}/{info['path']}"
        with TemporaryDirectory(dir=target.parent) as tmp:
            file = Path(tmp) / "file"
            local = MODULE / "evidence" / f"rubq_{role}.jsonl"
            if name == "RuBQRetrieval" and role in ("qrels", "queries") and local.is_file():
                try:
                    _check_source(local, info)
                except ValueError:
                    pass
                else:
                    shutil.copyfile(local, file)
            if not file.exists():
                curl = "curl.exe" if os.name == "nt" else "curl"
                subprocess.run([curl, "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                                "--connect-timeout", "20", "--max-time", "1800", "--output", str(file), url],
                               check=True)
            checksum = _check_source(file, info)
            file.replace(target)
            return name, role, checksum
    jobs = [(n, s, role, info) for n, s in SOURCES.items() for role, info in s["files"].items()]
    hashes = defaultdict(dict)
    with FileLock(str(base / "download.lock")), ThreadPoolExecutor(max_workers=4) as pool:
        for name, role, checksum in pool.map(get, jobs):
            hashes[name][role] = checksum
    return dict(hashes)


@dataclass(frozen=True)
class Query:
    qid: str
    text: str
    candidates: tuple[int, ...] | None
    excluded: tuple[int, ...]
    gold: dict[int, int]
    split: str
    group: str
    outside_gold: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Task:
    name: str
    kind: str
    metric: str
    revision: str
    doc_ids: tuple[str, ...]
    doc_texts: tuple[str, ...]
    queries: tuple[Query, ...]
    protocol: dict


def _rows(work, spec, role):
    info = spec["files"][role]
    path = Path(work) / "sources" / spec["revision"] / info["path"]
    if path.suffix == ".parquet":
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=2048):
            yield from batch.to_pylist()
    elif path.suffix == ".zip":
        # Read one known member; never extract user- or network-supplied paths.
        with ZipFile(path) as archive, archive.open("corpus.jsonl") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def _identifier(row):
    return str(row["id"] if "id" in row else row["_id"])


def _normal(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _split_queries(queries_by_task):
    """Union equal normalized texts and verified source-question keys across tasks."""
    parents = {}
    def root(item):
        parents.setdefault(item, item)
        while item != parents[item]:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    source_ids = defaultdict(list)
    data = json.loads((MODULE / "evidence/RuBQ_2.0_test.json").read_bytes())
    for row in data:
        source_ids[_normal(row["question_text"])].append(str(row["uid"]))
    items = {}
    for task, rows in queries_by_task.items():
        for row in rows:
            qid, text = _identifier(row), _normal(row["text"])
            if not text or (task, qid) in items:
                raise ValueError(f"Empty question or duplicate ID in {task}: {qid}")
            key = "text/" + text
            items[task, qid] = key
            root(key)
            if task.startswith("RuBQ"):
                aliases = ["rubq.uid/" + u for u in source_ids.get(text, [])]
            elif task == "MIRACLRetrievalHardNegatives.v2":
                aliases = ["miracl.ru.native/" + qid]
            else:
                # MIRACL reranking publishes enumerated dev_query IDs, not native IDs.
                aliases = []
            for uid in aliases:
                a, b = root(key), root(uid)
                parents[max(a, b)] = min(a, b)
    members = defaultdict(set)
    for item in parents:
        members[root(item)].add(item)
    ids = {r: hashlib.sha256("\n".join(sorted(group)).encode()).hexdigest() for r, group in members.items()}
    assigned = defaultdict(dict)
    for (name, qid), key in sorted(items.items()):
        group = ids[root(key)]
        split = "dev" if int(group[:16], 16) * 5 < 3 * 2**64 else "control"
        assigned[name][qid] = [group, split]
    return dict(assigned)


def _protocol(name):
    rerank = name.endswith("Reranking")
    return {
        "kind": "reranking" if rerank else "retrieval",
        "metric": "map_at_1000" if name == "RuBQReranking" else "ndcg_at_10",
        "hf_split": "dev" if name.startswith("MIRACL") else "test",
        "hf_subset": "ru" if name.startswith("MIRACL") else "default",
        "prompt": {"query": PROMPT + ("." if name == "RuBQReranking" else ""), "document": None},
        "content": {"query": "text", "document": "title + space + text when title nonempty"},
        "similarity": "cosine for reference encoders; benchmark accepts model ranking",
        "candidates": "published top_ranked" if rerank else "all corpus documents",
        "ignore_identical_ids": name == "RuBQRetrieval",
        "qrels": "published grades; absent entry is unjudged, contributes zero gain",
        "official": "pytrec_eval ranked scores; mean over scored queries rounded once to 5 decimals",
        "expected_ties": "uniform permutations within tied score blocks",
        "idcg_zero": 0, "larger_is_better": True,
        "mteb_source": SOURCES[name]["mteb_source"],
    }


def _assemble(work, name, groups):
    spec = SOURCES[name]
    protocol = _protocol(name)
    docs = []
    for row in _rows(work, spec, "corpus"):
        content = (row.get("title") or "") + " " + row["text"]
        content = content.strip()
        docs.append((hashlib.sha256(content.encode()).digest(), _identifier(row), content))
    docs.sort()
    doc_ids = tuple(entry[1] for entry in docs)
    texts = tuple(entry[2] for entry in docs)
    positions = {identifier: index for index, identifier in enumerate(doc_ids)}
    if len(doc_ids) != len(positions):
        raise ValueError(f"Duplicate documents in {name}")
    del docs
    pools = {}
    if protocol["kind"] == "reranking":
        for row in _rows(work, spec, "top_ranked"):
            qid = str(row["query-id"])
            pool = tuple(sorted(positions[str(d)] for d in row["corpus-ids"]))
            if qid in pools or len(pool) != len(set(pool)):
                raise ValueError(f"Duplicate candidate list or repeated candidate in {name}/{qid}")
            pools[qid] = pool
    gold = defaultdict(dict)
    outside = defaultdict(dict)
    for row in _rows(work, spec, "qrels"):
        qid = str(row["query-id"])
        source = str(row["corpus-id"])
        value = row["score"]
        if source not in positions:
            # The pinned MIRACL qrels include explicit zeros for documents outside
            # its mined corpus. Preserve the judgement by source ID for auditing.
            if value != 0 or name != "MIRACLRetrievalHardNegatives.v2" or source in outside[qid]:
                raise ValueError(f"Unexpected outside-corpus judgement {name}/{qid}/{source}")
            outside[qid][source] = 0
            continue
        idx = positions[source]
        if idx in gold[qid] or value not in (0, 1):
            raise ValueError(f"Unexpected grade or duplicate judgement {name}/{qid}")
        gold[qid][idx] = int(value)
    queries = []
    for row in _rows(work, spec, "queries"):
        qid = _identifier(row)
        group, split = groups[qid]
        excluded = ((positions[qid],) if protocol["ignore_identical_ids"] and qid in positions else ())
        pool = pools[qid] if protocol["kind"] == "reranking" else None
        grades = gold[qid]
        if pool is not None and set(pool) != set(grades):
            raise ValueError(f"Unjudged or out-of-pool candidate in pinned reranking task {name}/{qid}")
        queries.append(Query(qid, row["text"], pool, excluded, grades, split, group, outside[qid]))
    if set(gold) != set(groups) or (pools and set(pools) != set(groups)):
        raise ValueError(f"Question IDs do not match {name}")
    return Task(name, protocol["kind"], protocol["metric"], spec["revision"], doc_ids, texts,
                tuple(sorted(queries, key=lambda q: q.qid)), protocol)


def _inventory(task):
    counts = Counter(q.split for q in task.queries)
    labels = Counter(v for q in task.queries for v in q.gold.values())
    unreachable = sum(len(q.outside_gold) for q in task.queries)
    pairs = sum(len(q.candidates) if q.candidates is not None else len(task.doc_ids) for q in task.queries)
    return {"protocol": task.protocol, "revision": task.revision, "documents": len(task.doc_ids),
            "unique_encoded_texts": len(set(task.doc_texts)), "queries": len(task.queries),
            "dev": counts["dev"], "control": counts["control"], "positive": labels[1],
            "explicit_zero": labels[0] + unreachable, "outside_corpus_explicit_zero": unreachable,
            "all_zero_pools": sum(not any(q.gold.values()) for q in task.queries), "all_pairs": pairs,
            "excluded_same_id": sum(len(q.excluded) for q in task.queries),
            "unjudged_pairs_before_exclusions": pairs - sum(labels.values())}


def _native_list_audit(work, task):
    """Identify structural leakage using original order outside all scoring paths."""
    spec = SOURCES[task.name]
    by_id = {q.qid: q for q in task.queries}
    positions = {source: i for i, source in enumerate(task.doc_ids)}
    zero, perfect, prefix_labels = 0, 0, 0
    for row in _rows(work, spec, "top_ranked"):
        q = by_id[str(row["query-id"])]
        doc_ids = list(map(str, row["corpus-ids"]))
        grades = [q.gold[positions[d]] for d in doc_ids]
        if not any(grades):
            zero += 1
        elif grades == sorted(grades, reverse=True):
            perfect += 1
        prefix_labels += sum(d.startswith("apositive_" if grade else "negative_")
                             for d, grade in zip(doc_ids, grades))
    return {"lists": len(by_id), "ideal_dcg_zero": zero, "lists_positives_first": perfect,
            "pairs_with_label_encoded_in_id": prefix_labels,
            "zero_inclusive_oracle_ndcg": (len(by_id)-zero) / len(by_id)}


def _signature():
    h = hashlib.sha256()
    for path in (Path(__file__), MODULE / "data/task_sources.json", MODULE / "evidence/RuBQ_2.0_test.json"):
        # Git's line-ending conversion must not change logical rule identity.
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _prepared(work):
    base = Path(work) / "prepared"
    active = json.loads((base / "active.json").read_bytes())
    if active["release"] != _signature():
        raise ValueError("Pinned data or splitting rule changed; run prepare")
    release = base / active["release"]
    for name in ("manifest.json", "groups.json"):
        if _sha(release / name) != active["sha256"][name]:
            raise ValueError(f"Prepared data receipt mismatch: {name}")
    return release


def prepare(work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    with FileLock(str(work / "prepare.lock")):
        hashes = fetch(work)
        base = work / "prepared"
        base.mkdir(exist_ok=True)
        signature = _signature()
        release = base / signature
        if release.exists():
            prior = json.loads((release / "manifest.json").read_bytes())
            if prior["source_sha256"] != hashes:
                raise ValueError("Prepared source checksum mismatch")
            if (base / "active.json").is_file():
                current = json.loads((base / "active.json").read_bytes())
                if current["release"] == signature:
                    _prepared(work)
                    return prior
        else:
            groups = _split_queries({name: list(_rows(work, spec, "queries")) for name, spec in SOURCES.items()})
            stats = {}
            expected = {"MIRACLRetrievalHardNegatives.v2": (1000, 219114, 2833),
                        "RuBQRetrieval": (1692, 56826, 2845), "MIRACLReranking": (1247, 124700, 2436),
                        "RuBQReranking": (1551, 37447, 2602)}
            for name in SOURCES:
                task = _assemble(work, name, groups[name])
                stats[name] = s = _inventory(task)
                if task.kind == "reranking":
                    s["native_order_audit"] = _native_list_audit(work, task)
                if (s["queries"], s["documents"], s["positive"]) != expected[name]:
                    raise ValueError(f"Reference data inventory mismatch in {name}")
                del task
            manifest = {"rule": RULE, "signature": signature, "source_sha256": hashes, "tasks": stats,
                        "split": "SHA-256 on sorted connected source IDs and NFC casefolded whitespace-normalized texts; 60/40",
                        "family_shared_groups": {}}
            for family, ret in (("MIRACL", "MIRACLRetrievalHardNegatives.v2"), ("RuBQ", "RuBQRetrieval")):
                left = {g for g, _ in groups[ret].values()}
                right = {g for g, _ in groups[family + "Reranking"].values()}
                manifest["family_shared_groups"][family] = len(left & right)
            with TemporaryDirectory(dir=base) as tmp:
                staged = Path(tmp) / "release"
                staged.mkdir()
                _write_json(staged / "groups.json", groups)
                _write_json(staged / "manifest.json", manifest)
                staged.rename(release)
        hashes = {name: _sha(release / name) for name in ("manifest.json", "groups.json")}
        with TemporaryDirectory(dir=base) as tmp:
            pointer = Path(tmp) / "active.json"
            _write_json(pointer, {"release": signature, "sha256": hashes})
            pointer.replace(base / "active.json")
        return json.loads((release / "manifest.json").read_bytes())


def load_task(work, name):
    """Recover a task from immutable pinned source files without network access."""
    release = _prepared(work)
    manifest = json.loads((release / "manifest.json").read_bytes())
    spec = SOURCES[name]
    for role, info in spec["files"].items():
        path = Path(work) / "sources" / spec["revision"] / info["path"]
        if _check_source(path, info) != manifest["source_sha256"][name][role]:
            raise ValueError(f"Input corruption in {path}")
    groups = json.loads((release / "groups.json").read_bytes())[name]
    return _assemble(work, name, groups)


def load_tasks(work):
    return {name: load_task(work, name) for name in SOURCES}
