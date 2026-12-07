"""Read the paired historical BM25 channel and its independent frozen encoder targets."""

import gzip
from hashlib import sha256
import json
from pathlib import Path

from research.language_resources.storage import digest_file, read_json, safe_target
from .bm25_cycle import task_digest
from .task_cycle import _hash, published_manifest
from .task_features import feature_directory
from .task_models import _content_id


# The published second-cycle result ID covers both its per-task file hashes and
# the freeze that selected the original benchmark, feature package and first release.
BM25_RELEASE = "5398ea73180c6b7dd2121cc8fa7e9adfc34c03c808a64c5e3f0781781e660837"


def _checked(path, checksum):
    if digest_file(path) != checksum:
        raise ValueError(f"Published SHA-256 mismatch: {path.name}")
    return path


def _queries(task):
    queries = {q.qid: q for q in task.queries}
    if not queries or len(queries) != len(task.queries):
        raise ValueError(f"Empty or duplicate query IDs in {task.name}")
    return queries


def _metric(value):
    # Tolerate roundoff at the closed endpoints without rounding the actual value.
    if type(value) not in (float, int) or not -1e-12 <= value <= 1 + 1e-12:
        raise ValueError("Invalid published per-query metric")
    return value


def _releases(task, work):
    base = work / "bm25_second"
    pointer = read_json(base / "active.json")
    if not pointer or pointer["release"] != BM25_RELEASE:
        raise ValueError("Restore the published second-cycle BM25 release")
    directory = base / "releases" / BM25_RELEASE
    result = read_json(_checked(directory / "results.json", pointer["results_sha256"]))
    if _hash(result) != BM25_RELEASE or result["freeze"] != pointer["freeze"]:
        raise ValueError("BM25 release and freeze receipts disagree")
    freeze = read_json(safe_target(base / "freezes", pointer["freeze"] + ".json"))
    if _hash(freeze) != pointer["freeze"]:
        raise ValueError("Invalid BM25 freeze receipt")
    first_dir, first = published_manifest(work)
    protocol = freeze["protocol"]
    if (first_dir.name, first["freeze"]) != (protocol["first_release"], protocol["first_freeze"]):
        raise ValueError("BM25 and encoder releases refer to different first-cycle inputs")
    source = freeze["inputs"][task.name]
    entry = first["tasks"][task.name]
    if (entry["revision"], entry["metric"], entry["kind"], entry["queries"], entry["feature_package"]) != (
        task.revision, task.metric, task.kind, len(task.queries), source["feature_package"]
    ) or task_digest(task) != source["original"]:
        raise ValueError(f"Query, corpus or feature identity changed for {task.name}")
    return first, result, {
        "task": task.name, "task_sha256": source["original"], "first_release": first_dir.name,
        "first_freeze": first["freeze"], "bm25_release": BM25_RELEASE, "bm25_freeze": pointer["freeze"],
        "bm25_results_sha256": pointer["results_sha256"], "feature_package": entry["feature_package"],
    }


def _query_rows(path, queries, *, historical=False):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if historical and row["population"] == "external":
                continue
            if historical and row["population"] != "original":
                raise ValueError("Unknown population in published BM25 data")
            qid = row["qid"]
            if qid not in queries or qid in rows:
                raise ValueError(f"Unexpected or duplicate query ID in {path.name}: {qid}")
            query = queries[qid]
            if (row["group"], row["split"]) != (query.group, query.split):
                raise ValueError(f"Query group or split changed: {qid}")
            rows[qid] = row
    if rows.keys() != queries.keys():
        raise ValueError(f"Incomplete query coverage in {path.name}")
    return rows


def load_lemma_channel(task, work):
    """Return (by_qid, receipt). Form and lemma are tie-neutral, official_* are tie-sensitive."""
    work = Path(work)
    queries = _queries(task)
    first, result, receipt = _releases(task, work)
    name = task.name + ".jsonl.gz"
    path = safe_target(work / "bm25_second/releases" / BM25_RELEASE, name)
    receipt["bm25_rows_sha256"] = result["query_files"][name]
    bm25 = _query_rows(_checked(path, receipt["bm25_rows_sha256"]), queries, historical=True)

    first_freeze = read_json(safe_target(work / "cycles", first["freeze"] + "/freeze.json"))
    if _hash(first_freeze) != first["freeze"]:
        raise ValueError("Invalid first-cycle feature receipt")
    package = feature_directory(task, work)
    source = first_freeze["features"][task.name]
    if source["signature"] != package.name or package.name != receipt["feature_package"]:
        raise ValueError("Changed first-cycle feature package")
    receipt["feature_rows_sha256"] = source["files"]["queries.jsonl.gz"]
    features = _query_rows(_checked(package / "queries.jsonl.gz", receipt["feature_rows_sha256"]), queries)
    scores = {}
    for qid in queries:
        row, feature = bm25[qid], features[qid]
        if (row["pool_size"], row["nrel"]) != (feature["pool_size"], feature["nrel"]):
            raise ValueError(f"Different candidate pool or relevance count in BM25 row: {qid}")
        values = {}
        for mode, prefix in (("neutral", ""), ("official", "official_")):
            form = _metric(row["form"][mode])
            if abs(form - _metric(feature["metrics"]["bm25"][mode])) > 1e-12:
                raise ValueError(f"Published form BM25 differs from task features: {qid}/{mode}")
            values[prefix + "form"] = form
            values[prefix + "lemma"] = _metric(row["lemma"][mode])
        scores[qid] = values
    return scores, receipt


def load_encoder_targets(task, work):
    """Return ({model_id: {qid: tie-neutral metric}}, receipt) for every published control encoder."""
    work = Path(work)
    queries = _queries(task)
    first, _, receipt = _releases(task, work)
    report = read_json(_checked(safe_target(work, first["evaluation"]), first["evaluation_sha256"]))
    if _hash(report) != receipt["first_release"] or report["freeze"] != receipt["first_freeze"]:
        raise ValueError("First-cycle evaluation receipt differs from the published result")
    base = work / "model_validation"
    manifest = read_json(base / "active.json")
    if _hash(manifest) != report["model_control_sha256"]:
        raise ValueError("Encoder control receipt differs from the published evaluation")
    entries = manifest["tasks"][task.name]
    if not entries or entries.keys() != manifest["models"].keys():
        raise ValueError("Incomplete set of control encoders")
    axis = manifest["axes"][task.name]
    _checked(safe_target(safe_target(base, manifest["catalog"]), axis["path"]), axis["sha256"])
    receipt.update(evaluation_sha256=first["evaluation_sha256"], model_control_sha256=_hash(manifest),
                   coordinates_sha256=axis["sha256"], catalog=manifest["catalog"], models={})

    task_sha = _content_id(task)
    sizes = {}
    for q in queries.values():
        excluded = set(q.excluded)
        sizes[q.qid] = (len(task.doc_ids) - len(excluded) if q.candidates is None
                        else sum(i not in excluded for i in q.candidates))
    targets = {}
    for model, info in entries.items():
        progress = manifest["models"][model]
        data = read_json(_checked(safe_target(base, info["path"]), info["sha256"]))
        contract, rows = data["contract"], data["rows"]
        if (not progress["complete"] or progress["contract"]["model"]["model"] != model
                or progress["contract"]["catalog_sha256"] != manifest["catalog"]
                or (contract["vectors_sha256"], contract["coordinates_sha256"], contract["task_sha256"])
                != (progress["sha256"], axis["sha256"], task_sha)):
            raise ValueError(f"Scoring coordinates or encoder identity changed: {model}")
        # Use the first cycle's exact row serializer (which includes spaces).
        payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
        if sha256(payload).hexdigest() != data["rows_sha256"]:
            raise ValueError(f"Encoder target rows SHA-256 mismatch: {model}")
        if rows.keys() != queries.keys() or any(rows[qid]["pool_size"] != size for qid, size in sizes.items()):
            raise ValueError(f"Encoder query IDs or candidate counts differ: {model}")
        targets[model] = {qid: _metric(rows[qid]["neutral"]) for qid in queries}
        receipt["models"][model] = {
            "encoder": progress["contract"]["model"], "encoder_signature": progress["signature"],
            "scoring_contract": contract, "result_sha256": info["sha256"], "rows_sha256": data["rows_sha256"],
        }
    return targets, receipt
