"""Compare historical result-dataset revisions with the four local Russian task snapshots.

No model checkpoint, model prediction or published model score is opened.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as parquet

from research.language_resources.storage import atomic_json
from research.rumteb_benchmark_selection import task_data
from .panel import DEFAULT_WORK, REGISTRY, _download, _matches


MIR_RETRIEVAL = "MIRACLRetrievalHardNegatives.v2"
ARCHIVES = {
    MIR_RETRIEVAL: ("mteb/miracl-hard-negatives", "95c8db7d4a6e9c1d8a60601afd63d553ae20a2eb"),
    "MIRACLReranking": ("miracl/mmteb-miracl-reranking", "6d1962c527217f8927fca80f890f14f36b2802af"),
    "RuBQReranking": ("ai-forever/rubq-reranking", "2e96b8f098fa4b0950fc58eacadeb31c0d0c7fa2"),
    "RuBQRetrieval": ("ai-forever/rubq-retrieval", "e19b6ffa60b3bc248e0b41f4cc37c26a55c2a67b"),
}
NATIVE = ("mteb/MIRACLRetrieval_ru_top_250_only_w_correct-v2", "48ed2138da972a052c8fdc001a1e97a424bc6401")
HISTORICAL_FILES = [
    (ARCHIVES[MIR_RETRIEVAL], "miracl-hard-negatives.py", "miracl-hard-negatives.py", 6322, "b3db81acaec3d108b5865136571ab20a212ed535"),
    (ARCHIVES["MIRACLReranking"], "mmteb-miracl-reranking.py", "mmteb-miracl-reranking.py", 5623, "3659c5924724a48d27bc9b63748275327e0a8534"),
    (ARCHIVES["MIRACLReranking"], "data/bm25/ru.gz", "ru.gz", 13268092, "fbc55cd520cd8cae834498aee8ba5a7b20aa445c168ea0a4fac0822c8c8db3c6"),
    (ARCHIVES["RuBQReranking"], "test.jsonl.zip", "test.jsonl.zip", 8984472, "8475777de57c6e0848a07a6334358148a1fc6f93b1ca6d59d6be6ea1be314e2b"),
    (NATIVE, "corpus/test-00000-of-00001.parquet", "miracl-old-corpus.parquet", 99613820, "a1d0550706305e190833507dad4c3d6e428b51d1c25e4624720cf03f9868e41e"),
    (NATIVE, "queries/test-00000-of-00001.parquet", "miracl-old-queries.parquet", 53452, "5b8d8d811bf40e1d9bb6dc33777a5e2ad6d97c81ca9a824075284d017811983d"),
    (NATIVE, "data/test-00000-of-00001.parquet", "miracl-old-data.parquet", 110477, "78b1978f9b0c416b7ddc01377a2e0edabee2d17e13e759540a30d88e65d49328"),
]
FROZEN_POOL_AUDIT = "078eb26b05ee18f292a55a34490e21d9e3cfb1a3b035bf32d5b6fd209b57623b"


def _miracl_retrieval(work, audit):
    result = {}
    spec = task_data.SOURCES[MIR_RETRIEVAL]
    for role, directory in (("corpus", "corpus"), ("queries", "queries"), ("qrels", "data")):
        def keyed(row):
            if role == "qrels":
                return (str(row["query-id"]), str(row["corpus-id"])), row["score"]
            key = task_data._identifier(row)
            content = (row["title"], row["text"]) if role == "corpus" else row["text"]
            return key, sha256(json.dumps(content, ensure_ascii=False).encode()).digest()

        records = {}
        old = parquet.ParquetFile(audit / f"miracl-old-{directory}.parquet")
        for batch in old.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                key, value = keyed(row)
                if key in records:
                    raise ValueError(f"Duplicate historical {role} identifier: {key}")
                records[key] = value
        count = len(records)
        for row in task_data._rows(work, spec, role):
            key, value = keyed(row)
            if records.pop(key, None) != value:
                raise ValueError(f"Different Russian MIRACL retrieval {role}: {key}")
        if records:
            raise ValueError(f"Missing {role} identifiers in current corpus")
        result[role] = count
    return {"equal_records": result, "historical_wrapper_dependency": NATIVE}


def _miracl_reranking(work):
    # Reuse the independent native-Lucene replay of all published Russian dev candidates.
    path = work / "bm25_second/freezes" / (FROZEN_POOL_AUDIT + ".json")
    receipt = json.loads(path.read_bytes())
    fingerprint = sha256(json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()
    if fingerprint != FROZEN_POOL_AUDIT:
        raise ValueError("MIRACL candidate-pool audit receipt changed")
    fidelity = receipt["pool_fidelity"]
    return {"frozen_evidence": FROZEN_POOL_AUDIT, "candidate_sets": fidelity["exact_mteb_sets"],
            "candidate_text_occurrences": fidelity["matched_mteb_texts"],
            "native_top100_order": fidelity["matched_native_top100_positions"],
            "labels": receipt["sources"]["MIRACL"]["original_dev_verification"],
            "limit": "Converted candidate sets and labels verified. Tied scores may depend on document IDs."}


def _rubq_reranking(work, audit):
    spec = task_data.SOURCES["RuBQReranking"]
    def rows(role):
        return task_data._rows(work, spec, role)
    queries = {task_data._identifier(r): r["text"] for r in rows("queries")}
    docs = {task_data._identifier(r): r["text"] for r in rows("corpus")}
    grades = {(str(r["query-id"]), str(r["corpus-id"])): r["score"] for r in rows("qrels")}
    pools = {str(r["query-id"]): r["corpus-ids"] for r in rows("top_ranked")}
    counts = Counter()
    with ZipFile(audit / "test.jsonl.zip") as archive, archive.open("test.jsonl") as stream:
        for i, line in enumerate(stream):
            r = json.loads(line)
            q = f"test_query{i}"
            old = [(s, 1) for s in r["positive"]] + [(s, 0) for s in r["negative"]]
            current = [(docs[str(d)], grades[q, str(d)]) for d in pools.pop(q)]
            if r["query"] != queries.pop(q) or old != current:
                raise ValueError(f"Different Russian RuBQ reranking query, candidate order, text or grade: {q}")
            counts["queries"] += 1
            counts["ranked_candidate_occurrences"] += len(old)
            counts["positive_occurrences"] += len(r["positive"])
            counts["maximum_pool_size"] = max(counts["maximum_pool_size"], len(old))
            counts["opposite_grades_for_identical_text"] += bool(set(r["positive"]) & set(r["negative"]))
            counts["opposite_grades_for_trimmed_text"] += bool(
                {s.strip() for s in r["positive"]} & {s.strip() for s in r["negative"]})
    if queries or pools:
        raise ValueError("Additional RuBQ reranking queries in current release")
    return {"equal_raw_inputs": dict(counts),
            "limit": "Historical sklearn average_precision_score groups ties. Current ranked AP may differ on ties."}


def run(work, fetch=False):
    work = Path(work)
    audit = work / "model_representation/audit"
    registry = json.loads(REGISTRY.read_bytes())
    if fetch:
        task_data.fetch(work)
    for (repo, rev), remote, local, size, checksum in HISTORICAL_FILES:
        if fetch:
            _download(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{remote}", audit / local, size, checksum)
        if not _matches(audit / local, size, checksum):
            raise ValueError(f"Missing or changed historical file: {audit / local}; rerun with --fetch")
    metadata = {}
    for name, (repository, revision) in ARCHIVES.items():
        current = task_data.SOURCES[name]
        targets = [s["targets"][name] for s in registry["models"].values()]
        if {target[1] for target in targets} != {revision}:
            raise ValueError(f"Unsupported historical dataset revision for {name}")
        checksums = {k: task_data._check_source(work / "sources" / current["revision"] / f["path"], f)
                     for k, f in current["files"].items()}
        metadata[name] = {"historical": [repository, revision], "current": [current["repository"], current["revision"]],
                          "current_file_sha256": checksums, "axis": registry["task_axes"][name],
                          "historical_metric_fields": sorted({target[3] for target in targets})}
    if metadata["RuBQRetrieval"]["current"] != metadata["RuBQRetrieval"]["historical"]:
        raise ValueError("RuBQ retrieval revisions no longer match")
    report = {"metadata": metadata, MIR_RETRIEVAL: _miracl_retrieval(work, audit),
              "MIRACLReranking": _miracl_reranking(work), "RuBQReranking": _rubq_reranking(work, audit),
              "RuBQRetrieval": {"evidence": "Identical repository, revision and three verified input files."}}
    atomic_json(audit / "dataset-revisions.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=DEFAULT_WORK)
    cli.add_argument("--fetch", action="store_true", help="Download the verified public input files before comparison")
    args = cli.parse_args()
    run(args.work, args.fetch)
    print(args.work / "model_representation/audit/dataset-revisions.json")
