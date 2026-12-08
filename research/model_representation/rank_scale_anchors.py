"""Task-only scale from uniform candidate permutations, form BM25 and qrels-oracle rankings."""

from collections import Counter
import gzip
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import fmean

from research.language_resources.storage import digest_file, read_json
from research.rumteb_benchmark_selection.task_data import load_task
from research.rumteb_benchmark_selection.task_lemma_channel import BM25_RELEASE
from research.rumteb_benchmark_selection.task_metrics import score_query
from .representation import checksum

METRICS = {"MIRACLRetrievalHardNegatives.v2": "ndcg_at_10", "MIRACLReranking": "ndcg_at_10",
           "RuBQRetrieval": "ndcg_at_10", "RuBQReranking": "historical_ap"}


@lru_cache(maxsize=2048)
def chance(n, m, metric):
    """Binary relevance, occupancy-preserving uniform ordering under IID continuous random scores."""
    if type(n) is not int or type(m) is not int or not 0 <= m <= n or metric not in METRICS.values():
        raise ValueError("Expected a known metric and valid integer counts")
    if m == 0:
        return 0.
    if metric == "ndcg_at_10":
        discounts = [1 / math.log2(i + 1) for i in range(1, min(n, 10) + 1)]
        return (m / n) * math.fsum(discounts) / math.fsum(discounts[:m])
    if n == 1:
        return 1.
    # Conditional on a positive in position j, its j-1 predecessors contain
    # (j-1)(m-1)/(n-1) positives on average. AP averages precision at positives.
    harmonic = math.fsum(1 / j for j in range(1, n + 1))
    return (harmonic + (m-1) * (n-harmonic) / (n-1)) / n


def historical_ap(scores, grades):
    """Noninterpolated sklearn AP: all equal-score candidates enter in a single threshold step."""
    if len(scores) != len(grades) or not all(g in (0, 1) for g in grades):
        raise ValueError("Invalid binary AP judgments")
    sizes, positives = Counter(), Counter()
    for x, g in zip(scores, grades, strict=True):
        if not math.isfinite(x):
            raise ValueError("Nonfinite lexical score")
        sizes[x] += 1
        positives[x] += int(g)
    count = hits = 0
    terms = []
    for x in sorted(sizes, reverse=True):
        count += sizes[x]
        hits += positives[x]
        terms.append(positives[x] * hits / count)
    return math.fsum(terms) / hits if hits else 0.


def _read_rows(path, digest):
    if digest_file(path) != digest:
        raise ValueError(f"Task input digest differs: {path}")
    with gzip.open(path, "rt", encoding="utf8") as stream:
        yield from map(json.loads, stream)


def _reranking(work, name, rows, feature_key):
    import numpy as np
    task = load_task(work, name)
    queries = {q.qid: q for q in task.queries}
    directory = work / "features" / name / feature_key
    metadata = read_json(directory / "manifest.json")
    if metadata["signature"] != feature_key or metadata["task"] != name or metadata["revision"] != task.revision:
        raise ValueError("Different task or BM25 feature package")
    filename = "local-scores.jsonl.gz"
    centers = {}
    for item in _read_rows(directory/filename, metadata["files"][filename]):
        q = queries[item["qid"]]
        docs = item["doc_rows"]
        scores = item["scores"]["bm25"]
        if q.qid in centers or set(docs) != set(q.candidates) or len(docs) != len(q.candidates) or len(docs) != len(scores):
            raise ValueError("Expected a complete original candidate pool per query")
        ids = [task.doc_ids[d] for d in docs]
        grades = [q.gold[d] for d in docs]
        pos = np.flatnonzero(grades)
        scored = np.array(scores)
        reference = score_query(scored, pos, task.metric, ids=ids)["official"]
        if (len(pos) != rows[q.qid]["nrel"] or len(docs) != rows[q.qid]["pool_size"] or
                abs(reference-rows[q.qid]["form"]["official"]) > 1e-12):
            raise ValueError("Replayed BM25 scores, candidates or positive counts differ from the original release")
        if name == "RuBQReranking":
            if len(docs) > 1000 or not 0 < len(pos) < len(docs):
                raise ValueError("Outside the historical full AP sample")
            centers[q.qid] = historical_ap(scores, grades)
        else:
            # The historical evaluator numbers candidates by their original zero-based
            # position as *unpadded* strings. Converted corpus IDs use a 5-digit suffix.
            prefix = "candidate_" + q.qid + "_"
            positions = [int(d.removeprefix(prefix)) for d in ids]
            if (set(positions) != set(range(len(docs))) or
                    any(d != f"{prefix}{i:05d}" for d, i in zip(ids, positions, strict=True))):
                raise ValueError("Unexpected MIRACL candidate coordinates")
            centers[q.qid] = score_query(scored, pos, task.metric, ids=[str(i) for i in positions])["official"]
    if set(centers) != rows.keys() or queries.keys() != rows.keys():
        raise ValueError("Different original query population")
    return centers


def anchors(work):
    """Return unrounded macro means (plus E[BM25²]) on each official development/test population.

    chance is a reference expectation, not a guaranteed minimum. ceiling is the per-qrels
    ideal with the allowed candidate set, independent of any particular text encoder.
    """
    work = Path(work)
    base = work / "bm25_second"
    directory = base / "releases" / BM25_RELEASE
    release = read_json(directory / "results.json")
    if checksum(release) != BM25_RELEASE:
        raise ValueError("Unexpected immutable form BM25 release")
    freeze = read_json(base / "freezes" / (release["freeze"]+".json"))
    if checksum(freeze) != release["freeze"]:
        raise ValueError("Changed task or first-stage feature identities")
    values = {}
    for name, metric in METRICS.items():
        filename = name + ".jsonl.gz"
        rows = {}
        for row in _read_rows(directory/filename, release["query_files"][filename]):
            if row["population"] != "original":
                continue
            if row["qid"] in rows or row["nrel_outside"] != 0 or row["nrel_total"] != row["nrel"]:
                raise ValueError("Duplicated query or unreachable relevant document")
            rows[row["qid"]] = row
        if len(rows) != release["tasks"][name]["original"]["queries"]:
            raise ValueError("Incomplete original population")
        reference = {q: r["form"]["official"] for q, r in rows.items()}
        actual = (_reranking(work, name, rows, freeze["inputs"][name]["feature_package"])
                  if name.endswith("Reranking") else reference)
        chances = [chance(r["pool_size"], r["nrel"], metric) for r in rows.values()]
        values[name] = {"chance": fmean(chances), "bm25": fmean(actual.values()),
                        "bm25_squared": fmean(x*x for x in actual.values()),
                        "ceiling": fmean(r["nrel"] > 0 for r in rows.values()),
                        "queries": len(rows), "zero_positive": sum(r["nrel"] == 0 for r in rows.values()),
                        "pool_min": min(r["pool_size"] for r in rows.values()),
                        "pool_max": max(r["pool_size"] for r in rows.values()),
                        "converted_bm25": fmean(reference.values()),
                        "tie_sensitive_queries": sum(abs(actual[q]-x) > 1e-12 for q, x in reference.items()),
                        "metric": metric, "bm25_release": BM25_RELEASE}
        a = values[name]
        if not 0 <= a["chance"] < a["bm25"] < a["ceiling"] <= 1:
            raise ValueError("Unordered anchor points on the registered task")
    return values
