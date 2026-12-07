"""Post-publication TREC parity check for six external questions and both BM25 rankers."""

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json, safe_target
from . import bm25_scoring
from .bm25_cycle import assemble
from .task_audit import _trec
from .task_cycle import DEFAULT_WORK, _hash
from .task_index import tokens


TREC_METRICS = {"ndcg_at_10": "ndcg_cut.10", "map_at_1000": "map_cut.1000"}


def _sample(path, task, expected_hash):
    if digest_file(path) != expected_hash:
        raise ValueError(f"Damaged published query results for {task}")
    # Sample by group, ID and relevance coverage before reading either ranker's outcome.
    partial = task == "MIRACLRetrievalHardNegatives.v2"
    count = 3 if partial else 1
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [r for r in map(json.loads, stream) if r["population"] == "external"
                and r["nrel"] > 0 and (not partial or r["nrel_outside"] > 0)]
    groups, sample = set(), {}
    for row in sorted(rows, key=lambda r: int(r["qid"])):
        if row["group"] not in groups:
            groups.add(row["group"])
            sample[row["qid"]] = row
            if len(sample) == count:
                return sample
    raise ValueError(f"Insufficient eligible question groups in {task}")


def _evaluate_sample(work, task, reference, sample, feature_package, evaluator):
    probes = tuple(q for q in task.queries if q.qid in sample)
    if len(probes) != len(sample) or any(q.group != sample[q.qid]["group"] for q in probes):
        raise ValueError("Published question groups do not match the recovered cohort")
    scorer = bm25_scoring.build_scorer(reference, work)
    if scorer.package != feature_package:
        raise ValueError("The frozen reference document index changed")
    if task.kind == "retrieval":
        if task.doc_ids != reference.doc_ids or task.doc_texts != reference.doc_texts:
            raise ValueError("Retrieval requires the complete frozen corpus")
        form, lemma, local = scorer.form, scorer.lemma, None
    else:
        form, lemma, local = bm25_scoring._external_bags(replace(task, queries=probes), scorer.mapping)
    form_idf = bm25_scoring._idf(form, scorer.form)
    lemma_idf = bm25_scoring._idf(lemma, scorer.lemma)
    dl = 1.2 * (0.25 + 0.75 * form.length / max(1., scorer.form.length.mean()))
    reducer = TREC_METRICS[task.metric]
    measured = {}
    for q in probes:
        if q.excluded or (q.candidates is None) != (local is None):
            raise ValueError(f"Unexpected external pool for {task.name}/{q.qid}")
        ids = task.doc_ids if local is None else tuple(task.doc_ids[i] for i in q.candidates)
        idx = None if local is None else np.asarray([local[i] for i in q.candidates], dtype=np.int32)
        gold = {task.doc_ids[i]: grade for i, grade in q.gold.items()}
        pool = set(ids)
        if len(ids) != len(pool) or not gold.keys() <= pool or not pool.isdisjoint(q.outside_gold):
            raise ValueError("Invalid pool IDs or in/out-of-corpus judgments")
        if task.kind == "reranking" and (q.outside_gold or gold.keys() != pool):
            raise ValueError("Reranking requires exactly the judgments of the given candidate list")
        record = {"pool": len(ids), "positives_in": sum(gold.values()), "positives_out": sum(q.outside_gold.values())}
        row = sample[q.qid]
        if tuple(record.values()) != (row["pool_size"], row["nrel"], row["nrel_outside"]):
            raise ValueError("Recovered relevance or pool counts differ from the published row")
        gold.update(q.outside_gold)  # TREC includes unreachable retrieval positives in the ideal ranking.
        oracle = evaluator({q.qid: gold}, {reducer})
        words = sorted(set(tokens(q.text)))
        lemmas = dict.fromkeys(scorer.mapping.get(w, "?" + w) for w in words)
        for variant, terms, bag, weights in (("form", words, form, form_idf), ("lemma", lemmas, lemma, lemma_idf)):
            scores = bm25_scoring._score_terms(terms, bag, weights, dl, idx)
            run = {q.qid: dict(zip(ids, map(float, scores), strict=True))}
            value = oracle.evaluate(run)[q.qid][reducer.replace(".", "_")]
            target = row[variant]["official"]
            error = abs(value - target)
            if not error <= 1e-12:
                raise ValueError(f"TREC parity failure for {task.name}/{q.qid}/{variant}: {value} vs {target}")
            record[variant] = {"trec": value, "published": target, "abs_error": error}
        measured[q.qid] = record
    return measured


def run_audit(work):
    work = Path(work).resolve()
    base = work / "bm25_second"
    pointer = read_json(base / "active.json")
    if not pointer:
        raise ValueError("Publish the BM25 comparison with bm25_cycle evaluate before auditing it")
    release = safe_target(base / "releases", pointer["release"])
    result_file = release / "results.json"
    if digest_file(result_file) != pointer["results_sha256"]:
        raise ValueError("Published BM25 results failed SHA-256 verification")
    results = read_json(result_file)
    freeze = read_json(safe_target(base / "freezes", pointer["freeze"] + ".json"))
    if (_hash(results) != pointer["release"] or results["freeze"] != pointer["freeze"]
            or _hash(freeze) != pointer["freeze"]):
        raise ValueError("Published BM25 release and input receipts disagree")
    evaluator = _trec(work)
    original, external, rebuilt = assemble(work, freeze["pool_method"])
    if _hash(rebuilt) != pointer["freeze"]:
        raise ValueError("Current external inputs differ from the published BM25 comparison")
    queries = {}
    for task in freeze["protocol"]["tasks"]:
        filename = task + ".jsonl.gz"
        sample = _sample(safe_target(release, filename), task, results["query_files"][filename])
        queries[task] = _evaluate_sample(work, external[task], original[task], sample,
                                         freeze["inputs"][task]["feature_package"], evaluator)
    if read_json(base / "active.json") != pointer:
        raise ValueError("The published comparison changed during the audit")
    output = base / "audits" / "trec-parity.json"
    atomic_json(output, {"release": pointer["release"], "engine": "pytrec-eval-terrier 0.5.11", "queries": queries})
    errors = [q[v]["abs_error"] for rows in queries.values() for q in rows.values() for v in ("form", "lemma")]
    return {"report": str(output), "release": pointer["release"], "comparisons": len(errors), "max_abs_error": max(errors)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="Existing benchmark module work directory")
    print(json.dumps(run_audit(parser.parse_args().work), ensure_ascii=False, indent=2))
