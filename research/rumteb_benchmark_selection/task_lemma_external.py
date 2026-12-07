"""Independent encoder measurements on the preregistered sample of new BM25 question groups."""

import argparse
from dataclasses import replace
import gc
import gzip
from hashlib import sha256
import json
from pathlib import Path

from filelock import FileLock
import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json
from . import bm25_cycle, task_cycle, task_models
from .task_features import _positive_positions, feature_directory
from .task_index import tokens
from .task_metrics import DISCOUNT, score_query


def selected_groups(groups, count, prefix):
    distinct = set(groups)
    if len(distinct) < count:
        raise ValueError("Fewer eligible groups than the registered sample")
    return sorted(distinct, key=lambda g: (sha256((prefix + g).encode("utf8")).digest(), g))[:count]


def _registration(work):
    registered = read_json(work / "lemma_prediction/frozen.json")
    protocol = read_json(task_models.MODULE / "data/lemma_prediction_protocol.json")
    if not registered or registered != {"digest": task_cycle._hash(protocol), "protocol": protocol}:
        raise ValueError("Register the prediction protocol before obtaining encoder outcomes")
    for name, checksum in protocol["inputs"].items():
        if digest_file(work / name) != checksum:
            raise ValueError(f"Registered input changed: {name}")
    return registered


def _sampling(work, protocol):
    base = work / "bm25_second"
    active = read_json(base / "active.json")
    release = base / "releases" / active["release"]
    if digest_file(release / "results.json") != active["results_sha256"]:
        raise ValueError("Changed reference BM25 release")
    reference = read_json(release / "results.json")
    if task_cycle._hash(reference) != active["release"]:
        raise ValueError("Invalid BM25 release address")
    sample = protocol["external_sample"]
    selected = {}
    for name in protocol["tasks"]:
        filename = name + ".jsonl.gz"
        if digest_file(release / filename) != reference["query_files"][filename]:
            raise ValueError(f"Changed registered BM25 query file for {name}")
        with gzip.open(release / filename, "rt", encoding="utf8") as stream:
            inputs = [row for row in map(json.loads, stream) if row["population"] == "external"]
        groups = set(selected_groups((r["group"] for r in inputs), sample["groups_per_task"], sample["prefix"]))
        rows = [r for r in inputs if r["group"] in groups]
        selected[name] = {
            r["qid"]: {k: r[k] for k in ("group", "pool_size", "nrel", "nrel_outside")} for r in rows
        }
        if len(selected[name]) != len(rows):
            raise ValueError(f"Duplicate external qid in {name}")
    return active, selected


def _compact(task, sample):
    queries = tuple(q for q in task.queries if q.qid in sample)
    if len(queries) != len(sample) or any(q.group != sample[q.qid]["group"] for q in queries):
        raise ValueError(f"Sample identity mismatch for {task.name}")
    if task.kind == "retrieval":
        if any(q.candidates is not None for q in queries):
            raise ValueError("Retrieval must use the entire corpus")
        return replace(task, queries=queries)
    used = sorted({i for q in queries for i in q.candidates})
    mapping = {old: new for new, old in enumerate(used)}
    return replace(
        task,
        doc_ids=tuple(task.doc_ids[i] for i in used),
        doc_texts=tuple(task.doc_texts[i] for i in used),
        queries=tuple(replace(q, candidates=tuple(mapping[i] for i in q.candidates),
                              excluded=tuple(mapping[i] for i in q.excluded),
                              gold={mapping[i]: v for i, v in q.gold.items()}) for q in queries),
    )


def _inputs(work, active, selected):
    freeze = read_json(work / "bm25_second/freezes" / (active["freeze"] + ".json"))
    if task_cycle._hash(freeze) != active["freeze"] or freeze["pool_method"] != "native_bm25_top100":
        raise ValueError("A verified native-pool BM25 release is required")
    original, external, fresh = bm25_cycle.assemble(work, freeze["pool_method"])
    if fresh != freeze:
        raise ValueError("Reconstructed tasks differ from the registered cohort")
    tasks = {name: _compact(task, selected[name]) for name, task in external.items()}
    lengths = {}
    for name, task in tasks.items():
        if task.kind == "retrieval":
            if task.doc_ids != original[name].doc_ids or task.doc_texts != original[name].doc_texts:
                raise ValueError("Changed retrieval corpus axes")
            directory = feature_directory(original[name], work)
            path = directory / "document-bags.npz"
            if digest_file(path) != read_json(directory / "manifest.json")["files"][path.name]:
                raise ValueError("Changed document lengths")
            with np.load(path, allow_pickle=False) as archive:
                # A document may have an empty bag. Difference adjacent cumulative TFs.
                total = np.r_[0, np.cumsum(archive["form_tf"], dtype=np.int64)]
                lengths[name] = np.diff(total[archive["form_ptr"]])
        else:
            lengths[name] = np.fromiter((len(tokens(t)) for t in task.doc_texts), dtype=np.int64)
        if len(lengths[name]) != len(task.doc_texts):
            raise ValueError("Document-length coordinates differ")
    return tasks, lengths


def _axes(tasks, work, root, original):
    original_dir = work / "model_validation" / original["catalog"]
    path = original_dir / "catalog.jsonl"
    if digest_file(path) != original["catalog"]:
        raise ValueError("Changed source vector catalogue")
    with path.open(encoding="utf8") as stream:
        coordinates = {tuple(json.loads(line)): i for i, line in enumerate(stream)}
    if len(coordinates) != original["unique_role_texts"]:
        raise ValueError("Duplicate or missing original vector coordinates")
    missing = {("query", q.text) for t in tasks.values() for q in t.queries}
    for t in tasks.values():
        missing.update(("passage", text) for text in t.doc_texts if ("passage", text) not in coordinates)
    missing.difference_update(coordinates.keys())
    items = sorted(missing, key=lambda x: (len(x[1]), x[0], x[1]))
    data = b"".join((json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for x in items)
    catalog = root / "vectors" / sha256(data).hexdigest()
    catalog.mkdir(parents=True, exist_ok=True)
    path = catalog / "catalog.jsonl"
    if path.exists() and digest_file(path) != catalog.name:
        raise ValueError("Damaged new text catalogue")
    if not path.exists():
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(data)
        tmp.replace(path)
    # Nonnegative rows resolve in the original vector generation. Negative rows resolve in the new generation.
    coordinates.update({pair: -(i + 1) for i, pair in enumerate(items)})
    axes, hashes = {}, {}
    for name, task in tasks.items():
        docs = np.array([coordinates["passage", t] for t in task.doc_texts], dtype="<i4")
        queries = np.array([coordinates["query", q.text] for q in task.queries], dtype="<i4")
        axes[name] = docs, queries
        hashes[name] = {k: sha256(v.tobytes()).hexdigest() for k, v in (("queries", queries), ("documents", docs))}
        if task.kind == "retrieval":
            prior = original["axes"][name]
            path = original_dir / prior["path"]
            if digest_file(path) != prior["sha256"]:
                raise ValueError("Original retrieval document coordinates changed")
            with np.load(path, allow_pickle=False) as z:
                if not np.array_equal(docs, z["documents"]):
                    raise ValueError("Text join differs from original retrieval corpus coordinates")
    return catalog, axes, hashes, len(items)


def _take(old, new, coordinates):
    use_old = coordinates >= 0
    if np.all(use_old):
        return old[coordinates]
    if not np.any(use_old):
        return new[-1 - coordinates]
    result = np.empty((len(coordinates), old.shape[1]), dtype="<f4")
    result[use_old] = old[coordinates[use_old]]
    result[~use_old] = new[-1 - coordinates[~use_old]]
    return result


def dense_metric(scores, positions, outside, metric):
    neutral = score_query(scores, positions, metric)["neutral"]
    if not outside:
        return neutral
    if outside < 0 or metric != "ndcg_at_10":
        raise ValueError("Only retrieval external nDCG has positives outside the corpus")
    inside = len(positions)
    return float(neutral * DISCOUNT[min(10, inside)] / DISCOUNT[min(10, inside + outside)])


def _score(task, old, new, axes, lengths, sample, model, output):
    docs = _take(old, new, axes[0])
    questions = _take(old, new, axes[1])
    full = np.arange(len(docs), dtype=np.int32)
    for q, vector in zip(task.queries, questions, strict=True):
        rows = full if q.candidates is None else np.array(q.candidates, dtype=np.intp)
        scores = task_models._cosines(vector, docs if rows is full else docs[rows])
        if q.excluded:
            keep = ~np.isin(rows, q.excluded)
            rows, scores = rows[keep], scores[keep]
        positive, _ = _positive_positions(q, rows)
        outside = sum(q.outside_gold.values())
        metadata = {"group": q.group, "pool_size": len(rows), "nrel": len(positive), "nrel_outside": outside}
        if metadata != sample[q.qid]:
            raise ValueError(f"Encoder pool/judgments differ from BM25 in {task.name}/{q.qid}")
        length = lengths if rows is full else lengths[rows]
        row = output.setdefault(q.qid, {**metadata, "qlen": len(tokens(q.text)),
                                        "doclen_mean": float(length.mean()) if len(rows) else 0., "targets": {}})
        row["targets"][model] = dense_metric(scores, positive, outside, task.metric)


def _implementation():
    return {p.name: sha256(p.read_text(encoding="utf8").encode()).hexdigest() for p in
            (Path(__file__), task_models.MODULE / "task_index.py", task_models.MODULE / "task_metrics.py",
             task_models.MODULE / "task_features.py", Path(task_models.__file__))}


def evaluate(work):
    work = Path(work).resolve()
    root = work / "lemma_prediction/external"
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "evaluate.lock")):
        registered = _registration(work)
        active, sample = _sampling(work, registered["protocol"])
        original = read_json(work / "model_validation/active.json")
        print("Rebuilding external task coordinates from the registered native sources", flush=True)
        tasks, lengths = _inputs(work, active, sample)
        gc.collect()
        cat, axes, hashes, count = _axes(tasks, work, root, original)
        print(f"{count} new role/text pairs, {original['unique_role_texts']} existing", flush=True)
        info = {"freeze": registered["digest"], "bm25_release": active["release"],
                "old_catalog": original["catalog"], "new_catalog": cat.name, "new_role_texts": count,
                "axes": hashes, "models": {}, "implementation": _implementation()}
        result = {"info": info, "tasks": {name: {} for name in tasks}}
        for spec in task_models.probes.MODELS:
            model = spec["model"]
            prior = original["models"][model]
            old_dir = work / "model_validation" / original["catalog"] / task_models._slug(model)
            if (digest_file(old_dir / "vectors.npy") != prior["sha256"] or
                    prior["contract"]["worker_sha256"] != digest_file(task_models.WORKER)):
                raise ValueError("Changed source vectors or worker")
            new_dir = task_models._infer(work, cat, spec)
            current = read_json(new_dir / "progress.json")
            if (not current["complete"] or digest_file(new_dir / "vectors.npy") != current["sha256"]
                    or current["contract"]["catalog_sha256"] != cat.name or
                    {k:v for k,v in current["contract"].items() if k != "catalog_sha256"} !=
                    {k:v for k,v in prior["contract"].items() if k != "catalog_sha256"}):
                raise ValueError("Incremental encoder contract differs from the registered source")
            old = np.load(old_dir / "vectors.npy", allow_pickle=False, mmap_mode="r")
            new = np.load(new_dir / "vectors.npy", allow_pickle=False, mmap_mode="r")
            if (old.shape[0] != original["unique_role_texts"] or new.shape != (count, old.shape[1])
                    or new.dtype != np.float32 or old.dtype != np.float32):
                raise ValueError("Unexpected vector shape or precision")
            info["models"][model] = {"original_sha256": prior["sha256"], "incremental": current}
            for name, task in tasks.items():
                _score(task, old, new, axes[name], lengths[name], sample[name], model, result["tasks"][name])
            del old, new
            print(f"Completed all sampled lists for {model}", flush=True)
        digest = task_cycle._hash(result)
        output = root / (digest + ".json")
        if output.exists() and read_json(output) != result:
            raise ValueError("Existing external targets were damaged")
        atomic_json(output, result)
        publication = {"generation": digest, "sha256": digest_file(output)}
        previous = read_json(root / "active.json")
        if previous and previous != publication:
            raise ValueError("Replayed external measurements differ from previous publication")
        atomic_json(root / "active.json", publication)
        return publication


def load_targets(work):
    """Verify the published dense rows, selected groups, original and incremental vector receipts."""
    work = Path(work).resolve()
    registered = _registration(work)
    root = work / "lemma_prediction/external"
    published = read_json(root / "active.json")
    if not published:
        raise FileNotFoundError("Run task_lemma_external evaluate with the original encoder interpreter")
    path = root / (published["generation"] + ".json")
    if digest_file(path) != published["sha256"]:
        raise ValueError("Changed external measurement artifact")
    result = read_json(path)
    info = result["info"]
    active, sample = _sampling(work, registered["protocol"])
    if (task_cycle._hash(result) != published["generation"] or info["freeze"] != registered["digest"]
            or info["implementation"] != _implementation() or info["bm25_release"] != active["release"]
            or set(result["tasks"]) != set(sample) or set(info["models"]) != set(task_models.MODEL_IDS)):
        raise ValueError("External measurements do not match the active experiment")
    for name, expected in sample.items():
        rows = result["tasks"][name]
        if rows.keys() != expected.keys():
            raise ValueError("Mismatching question sample")
        for key, r in rows.items():
            if ({k:r[k] for k in expected[key]} != expected[key] or set(r["targets"]) != set(task_models.MODEL_IDS)
                    or any(not (0 <= v <= 1 + 1e-12) for v in r["targets"].values())):
                raise ValueError("Invalid external dense measurements")
    old = read_json(work / "model_validation/active.json")
    new_root = root / "vectors" / info["new_catalog"]
    if info["old_catalog"] != old["catalog"] or digest_file(new_root / "catalog.jsonl") != new_root.name:
        raise ValueError("Encoder catalogue receipt mismatch")
    for model, receipt in info["models"].items():
        prior = old["models"][model]
        directory = new_root / task_models._slug(model)
        first = work / "model_validation" / old["catalog"] / task_models._slug(model)
        if (digest_file(first / "vectors.npy") != prior["sha256"] or prior["sha256"] != receipt["original_sha256"]
                or read_json(directory / "progress.json") != receipt["incremental"]
                or digest_file(directory / "vectors.npy") != receipt["incremental"]["sha256"]):
            raise ValueError("Encoder vector receipt mismatch")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate", "verify"])
    parser.add_argument("--work", type=Path, default=task_cycle.DEFAULT_WORK)
    args = parser.parse_args()
    if args.command == "evaluate":
        print(json.dumps(evaluate(args.work)))
    else:
        print(json.dumps({k: len(v) for k, v in load_targets(args.work)["tasks"].items()}))
