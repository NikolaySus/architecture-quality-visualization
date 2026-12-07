"""Reconstruct the Russian MIRACL author BM25 top-100 independently of the tested rankers."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import struct
import tarfile
from tempfile import TemporaryDirectory

from filelock import FileLock

from research.language_resources.storage import atomic_json, digest_file, read_json


MODULE = Path(__file__).resolve().parent
INDEX_NAME = "lucene-index.miracl-v1.0-ru.20221004.2b2856"
INDEX_URL = f"https://rgw.cs.uwaterloo.ca/pyserini/indexes/{INDEX_NAME}.tar.gz"
INDEX_SIZE = 5_955_535_508
INDEX_MD5 = "c1b974e298d9e1deeccae8b84a5bcd64"
RANGE = 8 << 20
RESERVE = 3 << 30
CURL = "curl.exe" if os.name == "nt" else "curl"
JARS = {
    "lucene-core": "5036ce5083e2ef55d88b1f5cb0dc543bc697ac79bde49f4c93905e7fed1abfac",
    "lucene-analysis-common": "97467f6177be7ea1c64cf7cfbdad8f8c18d472a18950106d35138dd05010a754",
}
RUN_URL = ("https://huggingface.co/datasets/miracl/miracl-reranking/resolve/"
           "6d1962c527217f8927fca80f890f14f36b2802af/data/bm25/ru.gz")
RUN_SHA = "fbc55cd520cd8cae834498aee8ba5a7b20aa445c168ea0a4fac0822c8c8db3c6"


def _chunk(start):
    end = min(start + RANGE, INDEX_SIZE) - 1
    proc = subprocess.run(
        [CURL, "-fsSL", "--retry", "4", "--retry-all-errors", "--connect-timeout", "20",
         "--max-time", "180", "--range", f"{start}-{end}", "--max-filesize", str(end-start+1), INDEX_URL],
        check=True, stdout=subprocess.PIPE)
    if len(proc.stdout) != end - start + 1:
        raise ValueError("Short MIRACL index range")
    return proc.stdout


class _Stream:
    def __init__(self, executor):
        self.executor = executor
        self.starts = iter(range(0, INDEX_SIZE, RANGE))
        self.queue = deque()
        self.md5 = hashlib.md5()
        self.sha256 = hashlib.sha256()
        self.buffer = memoryview(b"")
        self.received = 0
        for _ in range(8):
            self.schedule()

    def schedule(self):
        start = next(self.starts, None)
        if start is not None:
            self.queue.append(self.executor.submit(_chunk, start))

    def read(self, size):
        if not self.buffer and self.queue:
            block = self.queue.popleft().result()
            self.schedule()
            self.received += len(block)
            self.md5.update(block)
            self.sha256.update(block)
            if self.received % (256 << 20) == 0:
                print(f"MIRACL index {self.received:,}/{INDEX_SIZE:,}", flush=True)
            self.buffer = memoryview(block)
        value = self.buffer[:size]
        self.buffer = self.buffer[len(value):]
        return bytes(value)


def fetch_index(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    target = base / INDEX_NAME
    with FileLock(str(base/"index.lock")):
        if (target/"receipt.json").is_file():
            receipt = read_json(target/"receipt.json")
            if (receipt["md5"] != INDEX_MD5 or receipt["archive_bytes"] != INDEX_SIZE
                    or any(digest_file(target/n) != s for n, s in receipt["files"].items())):
                raise ValueError("Cached MIRACL index failed verification")
            return target
        with TemporaryDirectory(dir=base) as temp, ThreadPoolExecutor(max_workers=8) as executor:
            directory = Path(temp)/"lucene"
            directory.mkdir()
            incoming = _Stream(executor)
            hashes = {}
            with tarfile.open(fileobj=incoming, mode="r|gz", bufsize=1 << 20) as tar:
                for member in tar:
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or ".." in path.parts or "\\" in member.name:
                        raise ValueError("Invalid index archive member")
                    if member.isdir():
                        continue
                    name = path.name
                    if (not member.isfile() or name in hashes or name == "receipt.json"
                            or len(path.parts) > 2 or ":" in name):
                        raise ValueError("Unexpected index archive structure")
                    if shutil.disk_usage(directory).free < member.size + RESERVE:
                        raise OSError("Insufficient free space for MIRACL index and 3 GiB reserve")
                    with tar.extractfile(member) as src, (directory/name).open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    hashes[name] = digest_file(directory/name)
            while incoming.read(RANGE):
                pass
            if incoming.received != INDEX_SIZE or incoming.md5.hexdigest() != INDEX_MD5:
                raise ValueError("MIRACL index does not match the published MD5")
            if not hashes or not any(n.startswith("segments_") for n in hashes):
                raise ValueError("No Lucene segments in the verified source")
            atomic_json(directory/"receipt.json", {
                "archive_bytes": INDEX_SIZE, "url": INDEX_URL, "md5": INDEX_MD5,
                "archive_sha256": incoming.sha256.hexdigest(), "files": hashes})
            directory.rename(target)
    return target


def _source(url, path, checksum):
    if path.exists() and digest_file(path) == checksum:
        return
    with TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp)/"download"
        subprocess.run([CURL, "-fsSL", "--retry", "3", "--max-time", "300", "-o", str(target), url], check=True)
        if digest_file(target) != checksum:
            raise ValueError(f"Incorrect digest for {url}")
        target.replace(path)


def _runtime(base, jdk):
    jars = []
    for name, checksum in JARS.items():
        path = base/f"{name}-9.3.0.jar"
        _source(f"https://repo.maven.apache.org/maven2/org/apache/lucene/{name}/9.3.0/{path.name}",
                path, checksum)
        jars.append(str(path.resolve()))
    cp = os.pathsep.join(jars + [str(base.resolve())])
    program = MODULE/"MiraclPool.java"
    prefix = Path(jdk)/"bin" if jdk else None
    javac = str(prefix/"javac") if prefix else "javac"
    java = str(prefix/"java") if prefix else "java"
    subprocess.run([javac, "--release", "17", "-encoding", "UTF-8", "-cp", cp,
                    "-d", str(base), str(program)], check=True)
    return [java, "-Xmx2g", "-cp", cp, "MiraclPool"]


def _unpack(stream, n):
    value = stream.read(n)
    if len(value) != n:
        raise ValueError("Truncated first-stage search results")
    return value


def _string(stream):
    size, = struct.unpack(">i", _unpack(stream, 4))
    if size < 0 or size > (32 << 20):
        raise ValueError("Invalid MIRACL record length")
    return _unpack(stream, size).decode("utf-8")


def _search(command, index, topics_file, topics):
    with subprocess.Popen([*command, str(index), str(topics_file)], stdout=subprocess.PIPE) as p:
        try:
            for expected in topics:
                qid = _string(p.stdout)
                count, boundary, following = struct.unpack(">iff", _unpack(p.stdout, 12))
                if qid != expected or not 0 <= count <= 100:
                    raise ValueError(f"Unexpected Lucene result for {expected}")
                docs = []
                for _ in range(count):
                    doc = json.loads(_string(p.stdout))
                    docs.append((doc["docid"], (doc["title"] + " " + doc["text"]).strip()))
                yield qid, docs, boundary, following
            if p.stdout.read(1) or p.wait() != 0:
                raise ValueError("MIRACL search worker did not complete cleanly")
        finally:
            if p.poll() is None:
                p.kill()


def _official_topk(path):
    runs = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            qid, _, doc, _, score, _ = line.split()
            runs[qid][doc] = float(score)
    result = {}
    for qid, scores in runs.items():
        ranked = sorted(scores, key=scores.get, reverse=True)
        ids = ranked[:100]
        cut = scores[ids[-1]]
        result[qid] = ids, {d for d in ranked if scores[d] == cut}
    return result


def _validate(command, index, source, work, run):
    from .task_data import load_task
    from .bm25_miracl import _topics
    original = load_task(work, "MIRACLReranking")
    topics = _topics(source)
    originals = {q.text: q for q in original.queries}
    official = _official_topk(run)
    if (len(topics) != 1252 or len(originals) != 1247 or set(official) != set(topics)
            or not set(originals).issubset(topics.values())):
        raise ValueError("Unexpected published MIRACL dev controls")
    matches = Counter()
    changed = []
    for qid, docs, boundary, following in _search(command, index, source, topics):
        actual_ids = [d for d, _ in docs]
        reference_ids, published_boundary = official[qid]
        matches["matched_native_top100_positions"] += sum(a == b for a, b in zip(actual_ids, reference_ids))
        matches["matched_native_members"] += len(set(actual_ids) & set(reference_ids))
        matches["exact_native_lists"] += actual_ids == reference_ids
        members_equal = set(actual_ids) == set(reference_ids)
        matches["exact_native_sets"] += members_equal
        q = originals.get(topics[qid])
        text_match = True
        text_shared = None
        if q is not None:
            published = Counter(original.doc_texts[d] for d in q.candidates)
            observed = Counter(text for _, text in docs)
            text_match = published == observed
            text_shared = (published & observed).total()
            matches["matched_mteb_texts"] += text_shared
            matches["exact_mteb_sets"] += text_match
        if not members_equal or not text_match:
            delta_ids = set(actual_ids) ^ set(reference_ids)
            tie_equivalent = bool(delta_ids) and boundary == following and delta_ids <= published_boundary
            changed.append({"qid": qid, "only_boundary_tie": tie_equivalent,
                            "native_shared": len(set(actual_ids) & set(reference_ids)),
                            "text_shared": text_shared})
    stats = {"native_dev_queries": len(topics), "native_dev_pairs": len(topics)*100,
             "mteb_queries": len(originals), "mteb_pairs": len(originals)*100, **matches,
             "set_differences": changed}
    if any(not d["only_boundary_tie"] for d in changed):
        atomic_json(run.parent/"failed-fidelity.json", stats)
        raise ValueError(f"Dev candidate sets differ in {len(changed)} queries; see failed-fidelity.json")
    return stats


def build_pools(work, jdk=None):
    from .bm25_miracl import _acquire, _topics
    work = Path(work)
    files = _acquire(work)
    base = work/"bm25_second"/"sources"/"miracl_pool"
    index = fetch_index(base)
    with FileLock(str(base/"pools.lock")):
        run = base/"official-dev.gz"
        _source(RUN_URL, run, RUN_SHA)
        command = _runtime(base, jdk)
        validation = _validate(command, index, files["old_topics"], work, run)
        print("Dev candidate fidelity", json.dumps(validation, ensure_ascii=True), flush=True)
        topics = _topics(files["topics"])
        target_dir = base/"pools"
        target_dir.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=base) as tmp:
            staged = Path(tmp)/"train-pools.jsonl.gz"
            sizes = Counter()
            with staged.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                                         compresslevel=3, mtime=0) as out:
                for n,(qid, docs, _, _) in enumerate(_search(command, index, files["topics"], topics), 1):
                    out.write((json.dumps([qid, docs], ensure_ascii=False, separators=(",", ":"))+"\n").encode())
                    sizes[len(docs)] += 1
                    if n % 500 == 0:
                        print(f"MIRACL train top100 {n}/{len(topics)}", flush=True)
            if sum(sizes.values()) != len(topics):
                raise ValueError("Incomplete MIRACL train search")
            checksum = digest_file(staged)
            target = target_dir/(checksum+".jsonl.gz")
            if target.exists():
                if digest_file(target) != checksum:
                    raise ValueError("Damaged content-addressed MIRACL pool")
            else:
                staged.replace(target)
        receipt = {"rule": "native_bm25_top100", "pool_fidelity": validation,
                   "topics_sha256": digest_file(files["topics"]), "topics_count": len(topics),
                   "train_pool_sizes": dict(sorted(sizes.items())), "pool_sha256": checksum,
                   "dev_run_sha256": RUN_SHA, "dev_run_url": RUN_URL, "jdk_target": 17,
                   "first_stage": {"analyzer":"RussianAnalyzer", "k1":0.9, "b":0.4, "hits":1000,
                                   "retain":100, "duplicate_query_terms":"count as boosts"},
                   "lucene": "9.3.0", "jars": JARS, "index_md5": INDEX_MD5,
                   "index_sha256": read_json(index/"receipt.json")["archive_sha256"],
                   "worker_sha256": hashlib.sha256((MODULE/"MiraclPool.java").read_text(encoding="utf-8").encode()).hexdigest()}
        atomic_json(base/"pools.json", receipt)
        return receipt


def native_pools(work, topics):
    base = Path(work)/"bm25_second"/"sources"/"miracl_pool"
    receipt = read_json(base/"pools.json")
    if not receipt:
        raise FileNotFoundError("Build verified MIRACL native pools with bm25_miracl_pool --build-pools")
    checksum = receipt["pool_sha256"]
    if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
        raise ValueError("Invalid content address for the MIRACL pool")
    path = base/"pools"/(checksum+".jsonl.gz")
    from .bm25_miracl import FILES, _topics
    topics_path = base.parent/"miracl"/"topics.miracl-v1.0-ru-train.tsv"
    if (digest_file(topics_path) != FILES["topics"][1] or receipt["topics_sha256"] != FILES["topics"][1]
            or _topics(topics_path) != topics or receipt["topics_count"] != len(topics)
            or digest_file(path) != receipt["pool_sha256"] or receipt["index_md5"] != INDEX_MD5
            or receipt["dev_run_sha256"] != RUN_SHA
            or any(not d["only_boundary_tie"] for d in receipt["pool_fidelity"]["set_differences"])):
        raise ValueError("MIRACL native pool receipt or inputs differ")
    def records():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    return records(), receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=MODULE/"work")
    cli.add_argument("--build-pools", action="store_true", help="Build verified dev and train top-100 lists.")
    cli.add_argument("--jdk", type=Path, help="Home of JDK 17 or newer.")
    option = cli.parse_args()
    if option.build_pools:
        print(build_pools(option.work, option.jdk), flush=True)
    else:
        print(fetch_index(option.work/"bm25_second"/"sources"/"miracl_pool"), flush=True)
