"""Compare two fixed task-level predictions with published Russian MTEB encoder means."""

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import re
from statistics import fmean, median

from research.language_resources.storage import atomic_json, digest_file, read_json, safe_target
from .task_cycle import DEFAULT_WORK, MODULE, _hash


TASKS = {
    "MIRACLRetrievalHardNegatives.v2": ("ru", "dev", "ndcg_at_10"),
    "MIRACLReranking": ("ru", "dev", "ndcg_at_10"),
    "RuBQRetrieval": ("default", "test", "ndcg_at_10"),
    "RuBQReranking": ("default", "test", "map_at_1000"),
}
LEADERBOARD = "https://mteb-leaderboard-backend.hf.space/v1"
BENCHMARK = "MTEB(rus, v1.1)"
PROTOCOL = MODULE / "data/lemma_prediction_protocol.json"


def _score(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"Invalid score on the 0–1 scale: {value!r}")
    return value


def _by_model(rows):
    result = {row["model"]["name"]: row for row in rows}
    if len(result) != len(rows) or "" in result:
        raise ValueError("The leaderboard contains duplicate or empty model IDs")
    return result


def _load_panel(evidence):
    path = evidence / "rus_benchmark_scores.json"
    book = read_json(path)
    if book["benchmarkName"] != BENCHMARK:
        raise ValueError("Unexpected Russian benchmark")
    all_models = _by_model(book["rows"])
    receipts = {path.name: {"sha256": digest_file(path), "canonical_sha256": _hash(book),
                            "url": LEADERBOARD + "/benchmarks/MTEB%28rus%2C%20v1.1%29/scores"}}
    for task, (subset, split, metric) in TASKS.items():
        path = evidence / (task + "_scores.json")
        table = read_json(path)
        if table["task"]["name"] != task or table["task"]["mainScore"] != metric:
            raise ValueError(f"Unexpected published task or main metric: {task}")
        scores = {model: row["subsetScores"].get(subset, {}).get(split)
                  for model, row in _by_model(table["rows"]).items()}
        actual = {m: _score(v) for m, v in scores.items() if v is not None}
        reference = {m: _score(r["scoresByTask"][task]) for m, r in all_models.items()
                     if r["scoresByTask"].get(task) is not None}
        if actual != reference:
            raise ValueError(f"The benchmark and {subset}/{split} snapshots disagree for {task}")
        receipts[path.name] = {"sha256": digest_file(path), "canonical_sha256": _hash(table),
                               "url": f"{LEADERBOARD}/tasks/{task}/scores",
                               "subset": subset, "split": split, "metric": metric, "models": len(actual)}
    return all_models, receipts


def _original_predictions(work):
    base = work / "bm25_second"
    pointer = read_json(base / "active.json")
    if not pointer:
        raise ValueError("The completed BM25 comparison is required")
    release = safe_target(base / "releases", pointer["release"])
    result_path = release / "results.json"
    if digest_file(result_path) != pointer["results_sha256"]:
        raise ValueError("The published BM25 results failed SHA-256 verification")
    result = read_json(result_path)
    if _hash(result) != pointer["release"] or result["freeze"] != pointer["freeze"]:
        raise ValueError("Inconsistent BM25 release")
    predictions = {}
    for task in TASKS:
        path = release / (task + ".jsonl.gz")
        if digest_file(path) != result["query_files"][path.name]:
            raise ValueError(f"The published BM25 questions changed for {task}")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = [row for row in map(json.loads, stream) if row["population"] == "original"]
        summary = result["tasks"][task]["original"]
        if len(rows) != summary["queries"] or len({r["qid"] for r in rows}) != len(rows):
            raise ValueError(f"Invalid original question population in {task}")
        form, lemma = (fmean(_score(row[mode]["official"]) for row in rows) for mode in ("form", "lemma"))
        if not all(math.isclose(x, summary[k], abs_tol=1e-12, rel_tol=0)
                   for x, k in ((form, "official_form"), (lemma, "official_lemma"))):
            raise ValueError(f"BM25 query means differ from the published summary in {task}")
        predictions[task] = {"questions": len(rows), "mean_form": form, "mean_lemma": lemma,
                             "p0": form, "p1": (form + lemma) / 2}
    return pointer, predictions


def _outcome(change):
    return "improved" if change < 0 else "worse" if change > 0 else "unchanged"


def _summary(cells):
    before = [r["ae0"] for r in cells]
    after = [r["ae1"] for r in cells]
    changes = [b - a for a, b in zip(before, after, strict=True)]
    return {"count": len(cells), "mae0": fmean(before), "mae1": fmean(after),
            "median_ae0": median(before), "median_ae1": median(after),
            "mean_paired_change": fmean(changes), "median_paired_change": median(changes),
            "improved": sum(x < 0 for x in changes), "worse": sum(x > 0 for x in changes),
            "unchanged": sum(x == 0 for x in changes)}


def _lineage_groups(models, candidates):
    """Group only documented HF parent chains. Missing metadata cannot establish independence."""
    roots = defaultdict(list)
    for name in models:
        node = name
        visited = set()
        while node in candidates:
            if node in visited:
                raise ValueError(f"Cyclic adaptedFrom lineage for {name}")
            visited.add(node)
            parent = candidates[node]["model"].get("adaptedFrom") or ""
            parent = parent.removeprefix("https://huggingface.co/").rstrip("/")
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", parent):
                break
            node = parent
        roots[node].append(name)
    groups = {}
    ungrouped = []
    for root, members in sorted(roots.items()):
        if len(members) == 1:
            ungrouped.extend(members)
            continue
        by_task = {task: _summary([models[name]["tasks"][task] for name in members]) for task in TASKS}
        cells = [r for name in members for r in models[name]["tasks"].values()]
        groups[root] = {"models": members, "by_task": by_task, "pooled_cells": _summary(cells)}
    return {"rule": "Only shared transitive adaptedFrom Hugging Face IDs in the published metadata. "
                    "Coverage is incomplete; ungrouped models have no documented co-member in the panel.",
            "groups": groups, "ungrouped": sorted(ungrouped)}


def _assess(all_models, predictions):
    """Each model has equal weight on all four tasks. delta = AE1 − AE0."""
    models, excluded = {}, {}
    for name, row in sorted(all_models.items()):
        model = row["model"]
        missing = [task for task in TASKS if row["scoresByTask"].get(task) is None]
        reasons = []
        if model["modelType"] != "dense":
            reasons.append("not_dense")
        if model["openWeights"] is not True:
            reasons.append("weights_not_marked_open")
        if missing:
            reasons.append("incomplete_scores")
        if reasons:
            excluded[name] = {"reasons": reasons, "missing": missing}
            continue
        cells = {}
        for task in TASKS:
            value = _score(row["scoresByTask"][task])
            p = predictions[task]
            e0, e1 = p["p0"] - value, p["p1"] - value
            change = abs(e1) - abs(e0)
            cells[task] = {"observed": value, "error0": e0, "error1": e1,
                           "ae0": abs(e0), "ae1": abs(e1), "ae_change": change, "direction": _outcome(change)}
        summary = _summary(list(cells.values()))
        models[name] = {"tasks": cells, "summary": summary, "direction": _outcome(summary["mean_paired_change"]),
                        "adapted_from": model.get("adaptedFrom"), "url": model.get("url"),
                        "target_tasks_marked_as_training": sorted(set(row.get("trainedOnTasks") or []) & TASKS.keys())}
    if not models:
        raise ValueError("No dense open-weight models have four complete outcomes")
    by_task = {}
    for task in TASKS:
        cells = [m["tasks"][task] for m in models.values()]
        by_task[task] = {**_summary(cells), "bias0": fmean(r["error0"] for r in cells),
                        "bias1": fmean(r["error1"] for r in cells)}
    pooled = _summary([c for m in models.values() for c in m["tasks"].values()])
    directions = {label: sum(m["direction"] == label for m in models.values())
                  for label in ("improved", "worse", "unchanged")}
    return {"models": models, "excluded": excluded, "by_task": by_task, "pooled_cells": pooled,
            "model_directions": directions, "documented_lineages": _lineage_groups(models, all_models)}


def run_panel(work=DEFAULT_WORK):
    work = Path(work)
    protocol = read_json(PROTOCOL)
    signature = _hash(protocol)
    if (signature != "199220da6131dd089e82abac9ae3c85086919ffaf7a30da43132e5d6ffecafda"
            or digest_file(work / "bm25_second/active.json") != protocol["inputs"]["bm25_second/active.json"]):
        raise ValueError("The panel requires the registered protocol and BM25 release")
    pointer, predictions = _original_predictions(work)
    candidates, receipts = _load_panel(MODULE / "evidence")
    evidence_hash = _hash({name: receipt["canonical_sha256"] for name, receipt in receipts.items()})
    if evidence_hash != "550227f629e0ca09defdc7f7c508f3b18e6ee36f972f2a16fad50b814e483510":
        raise ValueError("The published leaderboard snapshots changed")
    result = {"protocol": signature, "bm25_release": pointer, "sources": receipts, "evidence_sha256": evidence_hash,
              "design": protocol["secondary"], "prediction_population": "original official benchmark questions",
              "positive_ae_change_means": "higher absolute error", "predictions": predictions,
              **_assess(candidates, predictions)}
    if read_json(work / "bm25_second/active.json") != pointer:
        raise ValueError("The published BM25 results changed during the panel comparison")
    atomic_json(work / "lemma_prediction/panel/results.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    args = parser.parse_args()
    panel = run_panel(args.work)
    print(json.dumps({"file": str(args.work / "lemma_prediction/panel/results.json"),
                      "included": len(panel["models"]), "excluded": len(panel["excluded"]),
                      "by_task": panel["by_task"]}, ensure_ascii=False, indent=2))
