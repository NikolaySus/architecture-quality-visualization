"""External encoder validation. The text-only encoders never receive benchmarks' labels or IDs."""

from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile

from filelock import FileLock
import numpy as np

from research.language_resources import enrichment_probes as probes
from research.language_resources.storage import Workspace
from .task_metrics import score_query


MODULE = Path(__file__).resolve().parent
WORKER = MODULE / "task_models_worker.py"
MODEL_IDS = tuple(s["model"] for s in probes.MODELS)
ROLES = ("query", "passage")


def _sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", newline="\n", delete=False) as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
    os.replace(f.name, path)


def _read(path):
    return json.loads(path.read_bytes())


def _slug(model_id):
    if model_id not in MODEL_IDS:
        raise ValueError("Unknown control encoder")
    return model_id.replace("/", "--")


def _catalog(tasks, work):
    """Canonical text-only table shared across tasks; output order has no relevance information."""
    store = Path(work) / "model_validation"
    store.mkdir(parents=True, exist_ok=True)
    texts = {("query", q.text) for task in tasks.values() for q in task.queries}
    texts.update(("passage", d) for task in tasks.values() for d in task.doc_texts)
    # Group similar lengths for inference while breaking ties by immutable text.
    items = sorted(texts, key=lambda x: (len(x[1]), x[0], x[1]))
    indexes = {pair: i for i, pair in enumerate(items)}
    del texts
    h = sha256()
    with NamedTemporaryFile(mode="wb", dir=store, delete=False) as f:
        for pair in items:
            line = (json.dumps(pair, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf8")
            h.update(line)
            f.write(line)
    root = store / h.hexdigest()
    root.mkdir(exist_ok=True)
    cat = root / "catalog.jsonl"
    if cat.is_file() and _sha(cat) == h.hexdigest():
        Path(f.name).unlink()
    else:
        os.replace(f.name, cat)
    paths = {}
    for key, t in tasks.items():
        # Axes refer to the local versioned import of B and are only used for evaluation.
        docs = np.fromiter(
            (indexes["passage", s] for s in t.doc_texts), dtype=np.int32, count=len(t.doc_texts)
        )
        queries = np.asarray([indexes["query", q.text] for q in t.queries], dtype=np.int32)
        order_hash = sha256(docs.tobytes() + queries.tobytes() + len(docs).to_bytes(8, "little")).hexdigest()
        p = root / f"{key}-{order_hash[:24]}.indices.npz"
        valid = False
        if p.is_file():
            try:
                with np.load(p, allow_pickle=False) as earlier:
                    valid = np.array_equal(docs, earlier["documents"]) and np.array_equal(
                        queries, earlier["queries"]
                    )
            except (ValueError, OSError):
                pass
        if not valid:
            with NamedTemporaryFile(mode="wb", dir=root, delete=False) as f:
                np.savez(f, documents=docs, queries=queries)
            os.replace(f.name, p)
        paths[key] = p
    return root, paths


def _prefixes(spec):
    # These two fixed prompt roles are the published E5 asymmetric retrieval recipe.
    # None of the three encoders has an instruction template taking a task instruction.
    return {"query": spec["prefix"], "passage": "passage: " if spec["model"].startswith("intfloat/") else ""}


def _infer(work, root, spec):
    model_store = Workspace().root / "enrichment"
    checkpoint = probes._model_files(model_store, spec)
    destination = root / _slug(spec["model"])
    destination.mkdir(parents=True, exist_ok=True)
    specfile = destination / "encoder.json"
    contract = {
        "model": spec["model"],
        "revision": spec["revision"],
        "pooling": spec["pooling"],
        "prefixes": _prefixes(spec),
        "files": spec["files"],
    }
    _json(specfile, contract)
    progress = destination / "progress.json"
    vectors = destination / "vectors.npy"
    if vectors.exists() and progress.is_file():
        existing = _read(progress)
        ref = existing.get("contract", {})
        if (
            existing.get("complete")
            and ref.get("model") == contract
            and ref.get("catalog_sha256") == root.name
            and ref.get("worker_sha256") == _sha(WORKER)
            and existing["sha256"] == _sha(vectors)
        ):
            return destination
    if shutil.disk_usage(root).free < 1_000_000_000:
        raise OSError("Insufficient disk space for encoder vector checkpoint")
    chosen = os.environ.get("TASK_MODEL_PYTHON")
    python = Path(chosen) if chosen else probes._runtime(model_store)
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="true",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
    )
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            str(python),
            "-I",
            "-X",
            "utf8",
            str(WORKER),
            str(root / "catalog.jsonl"),
            str(checkpoint),
            str(specfile),
            str(destination),
        ],
        env=env,
        check=True,
    )
    return destination


def _content_id(task):
    # Reference changes must invalidate the metric cache even if the texts are identical.
    h = sha256()

    def update(item):
        h.update(json.dumps(item, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode())
        h.update(b"\n")

    update([task.name, task.revision, task.metric, task.protocol])
    for identifier in task.doc_ids:
        update(identifier)
    for q in task.queries:
        update([q.qid, q.candidates, q.excluded, sorted(q.gold.items())])
    return h.hexdigest()


def _cosines(qvec, docs):
    """Fixed-direction float32 cosine for normalized vectors, independent of input order."""
    return np.einsum("ij,j->i", docs, qvec, dtype=np.float32, optimize=False)


def _precision_sample(tasks, indices, directory):
    """Eight text-selected questions, with no access to their relevance grades."""
    vectors = np.load(directory / "vectors.npy", mmap_mode="r")
    result = []
    for key in sorted(tasks):
        t = tasks[key]
        if t.kind != "reranking":
            continue
        with np.load(indices[key], allow_pickle=False) as coord:
            docs, queries = coord["documents"], coord["queries"]
        sample = sorted(enumerate(t.queries), key=lambda row: sha256(row[1].text.encode()).digest())[:4]
        for row, q in sample:
            # The local panel includes close score neighbors; choose without gold, then test on CPU.
            pool = np.asarray(q.candidates, dtype=int)
            if not len(pool):
                continue
            scores = _cosines(vectors[queries[row]], vectors[docs[pool]])
            order = np.argsort(scores, kind="stable")
            close = np.argsort(np.diff(scores[order]), kind="stable")[:3]
            picked = np.unique(np.r_[order[close], order[close + 1], order[0], order[-1]])
            ix = np.append(picked, picked[-1])
            result.append(
                {
                    "query": q.text,
                    "passages": [t.doc_texts[p] for p in pool[ix]],
                    "scores": scores[ix].tolist(),
                }
            )
    return result


def _check_precision(tasks, indices, directory, spec):
    script = MODULE / "task_models_precision.py"
    sample = _precision_sample(tasks, indices, directory)
    if not sample:
        return {"queries": 0}
    sha = sha256(json.dumps(sample, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    contract = {
        "sample_sha256": sha,
        "script_sha256": _sha(script),
        "vectors": _read(directory / "progress.json")["sha256"],
    }
    report = directory / "precision.json"
    if report.is_file():
        prev = _read(report)
        if prev.get("contract") == contract:
            return prev
    root = Workspace().root / "enrichment"
    source = directory / "precision-sample.json"
    _json(source, sample)
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)
    temporary = directory / "precision-result.part"
    subprocess.run(
        [
            str(probes._runtime(root)),
            "-I",
            "-X",
            "utf8",
            str(script),
            str(source),
            str(directory / "encoder.json"),
            str(root / "probe-models" / spec["model"] / spec["revision"]),
            str(temporary),
        ],
        env=env,
        check=True,
    )
    result = {"contract": contract, **_read(temporary)}
    _json(report, result)
    temporary.unlink()
    return result


def _score(task, directory, index_file):
    progress = _read(directory / "progress.json")
    contract = {
        "vectors_sha256": progress["sha256"],
        "coordinates_sha256": _sha(index_file),
        "task_sha256": _content_id(task),
        "metric_code": _sha(MODULE / "task_metrics.py"),
        "validation_code": _sha(Path(__file__)),
        "scorer_numpy": np.__version__,
        "score_type": "float32 cosine dot of normalized vectors",
    }
    signature = sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    filename = directory / f"{task.name}-{signature[:24]}.results.json"
    if filename.is_file():
        cached = _read(filename)
        if cached["contract"] == contract:
            payload = json.dumps(cached["rows"], sort_keys=True, ensure_ascii=False).encode()
            if cached.get("rows_sha256") == sha256(payload).hexdigest():
                return filename
    vec = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
    with np.load(index_file, allow_pickle=False) as coord:
        # Dense float32 doc matrix only; at no point materialize all corpus x queries scores.
        docs = np.ascontiguousarray(vec[coord["documents"]])
        qq = vec[coord["queries"]]
    # pytrec_eval docno order is needed only in the official, tie-sensitive column.
    names = np.asarray(task.doc_ids)
    id_order = np.argsort(np.argsort(names, kind="stable"), kind="stable")
    rows = {}
    full = np.arange(len(docs), dtype=np.int32)
    # Gold enters only after every score for this query has been determined.
    for idx, q in enumerate(task.queries):
        pool = full if q.candidates is None else np.asarray(q.candidates, dtype=np.intp)
        scores = _cosines(qq[idx], docs if pool is full else docs[pool])
        if q.excluded:
            # Mask score coordinates. Copying the whole document matrix for each
            # excluded self-match otherwise writes hundreds of GiB per benchmark.
            keep = ~np.isin(pool, q.excluded)
            pool = pool[keep]
            scores = scores[keep]
        gold = [i for i, rel in q.gold.items() if rel > 0]
        positives = gold if pool is full else np.flatnonzero(np.isin(pool, gold))
        metric = score_query(scores, positives, task.metric, id_order if pool is full else id_order[pool])
        rows[q.qid] = {**metric, "pool_size": len(pool), "score_sha256": sha256(scores.tobytes()).hexdigest()}
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()
    _json(filename, {"contract": contract, "rows": rows, "rows_sha256": sha256(payload).hexdigest()})
    return filename


def evaluate_models(tasks, work):
    """Run or verify all three independent model controls, with checkpointed offline inference."""
    work = Path(work).resolve()
    base = work / "model_validation"
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base / "validation.lock")):
        root, indices = _catalog(tasks, work)
        # 3 float32 vector tables (at most 384D) plus the largest unfinished model and source catalog.
        with (root / "catalog.jsonl").open("rb") as stream:
            n = sum(1 for _ in stream)
        if shutil.disk_usage(work).free < n * 384 * 4 + 128_000_000:
            raise OSError("Insufficient disk space for external encoder validation")
        manifest = {
            "catalog": root.name,
            "unique_role_texts": n,
            "tasks": {},
            "models": {},
            "axes": {key: {"path": p.name, "sha256": _sha(p)} for key, p in indices.items()},
            "ground_truth_source": "local full inference; checked-in MTEB artifacts contain only aggregates",
            "gold_policy": "Worker receives text and published prompt role only. Judgments enter metric after scoring.",
        }
        for spec in probes.MODELS:
            model_id = spec["model"]
            directory = _infer(work, root, spec)
            manifest["models"][model_id] = _read(directory / "progress.json")
            manifest["models"][model_id]["near_tie_audit"] = _check_precision(tasks, indices, directory, spec)
            for task in tasks.values():
                file = _score(task, directory, indices[task.name])
                manifest["tasks"].setdefault(task.name, {})[model_id] = {
                    "path": file.relative_to(base).as_posix(),
                    "sha256": _sha(file),
                }
        _json(base / "active.json", manifest)
        return manifest


def load_model_rows(task, work):
    name = task if isinstance(task, str) else task.name
    base = Path(work) / "model_validation"
    entries = _read(base / "active.json")["tasks"][name]
    result = {}
    for model, info in entries.items():
        file = base / info["path"]
        if _sha(file) != info["sha256"]:
            raise ValueError("Damaged external model result")
        result[model] = {q: r["neutral"] for q, r in _read(file)["rows"].items()}
    if set(result) != set(MODEL_IDS):
        raise ValueError("Incomplete external controls")
    return result


def model_vectors(task, work, model_id):
    """Return (shared vector mmap, task document indices, task query indices) for optional diagnostics."""
    name = task if isinstance(task, str) else task.name
    base = Path(work) / "model_validation"
    manifest = _read(base / "active.json")
    root = base / manifest["catalog"]
    info = manifest["axes"][name]
    if _sha(root / info["path"]) != info["sha256"]:
        raise ValueError("Damaged validation coordinates")
    directory = root / _slug(model_id)
    expected = manifest["models"][model_id]["sha256"]
    if _read(directory / "progress.json").get("sha256") != expected or _sha(directory / "vectors.npy") != expected:
        raise ValueError("Encoder generation differs from the published manifest")
    with np.load(root / info["path"], allow_pickle=False) as z:
        return (
            np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False),
            z["documents"],
            z["queries"],
        )


if __name__ == "__main__":
    from .task_data import load_tasks

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else MODULE / "work"
    evaluate_models(load_tasks(path), path)
