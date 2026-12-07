"""Independent audits of benchmark rules and representation geometry."""

from hashlib import sha256
import gzip
import json
from importlib import metadata
from pathlib import Path
import sys

import numpy as np

from .task_metrics import DISCOUNT, metric_from_positive_counts, ranking_metrics


def chance(n, m, metric):
    if not m:
        return 0.0
    if metric == "ndcg_at_10":
        return float(m / n * DISCOUNT[min(10, n)] / DISCOUNT[min(10, m)])
    return metric_from_positive_counts([0] * m, [n] * m, [1] * m, metric)


def pool_audit(task, work, rows):
    """Coverage of the actual frozen BM25 shortlist and the neutral cutoff expectation."""
    from .task_features import feature_directory

    path = feature_directory(task, work) / "local-scores.jsonl.gz"
    rows = {r["qid"]: r for r in rows}
    measured, expected, missed, positives = [], [], 0, 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for q, pool in zip(task.queries, map(json.loads, f), strict=True):
            if q.qid != pool["qid"] or len(set(pool["doc_rows"])) != len(pool["doc_rows"]):
                raise ValueError("Invalid BM25 shortlist")
            relevant = {d for d, g in q.gold.items() if g > 0}.difference(q.excluded)
            if relevant:
                hits = len(relevant.intersection(pool["doc_rows"]))
                measured.append(hits / len(relevant))
                expected.append(rows[q.qid]["features"]["recall_at_100"])
                positives += len(relevant)
                missed += len(relevant) - hits
    return {
        "answerable_queries": len(measured),
        "recall_at_100": float(np.mean(measured)),
        "tie_neutral_recall_at_100": float(np.mean(expected)),
        "positive_documents": positives,
        "positive_documents_outside": missed,
    }


def _trec(work):
    try:
        from pytrec_eval import RelevanceEvaluator
    except ImportError:
        local = Path(work) / "evaluation-runtime"
        if not local.is_dir():
            raise RuntimeError("Install pytrec-eval-terrier==0.5.11 as described in README")
        sys.path.insert(0, str(local))
        from pytrec_eval import RelevanceEvaluator
    if metadata.version("pytrec-eval-terrier") != "0.5.11":
        raise ValueError("Expected pinned pytrec-eval-terrier 0.5.11")
    return RelevanceEvaluator


def _parity(evaluator, ids, grades, scores, metric):
    key = "map_cut_1000" if metric == "map_at_1000" else "ndcg_cut_10"
    truth = {"q": dict(zip(ids, map(int, grades)))}
    run = {"q": dict(zip(ids, map(float, scores)))}
    ref = evaluator(truth, {key.replace("_10", ".10")}).evaluate(run)["q"][key]
    ref_ours = ranking_metrics(scores, grades, metric=metric, ids=ids)["official"]
    if not np.isclose(ref, ref_ours, rtol=0, atol=1e-12):
        raise ValueError(f"Official metric mismatch: {ref} vs {ref_ours}")
    return float(abs(ref - ref_ours))


def benchmark_audit(tasks, work):
    evaluator = _trec(work)
    result = {}
    for name, task in tasks.items():
        expectations, counts, parity = [], [], []
        for query in task.queries:
            n = (len(task.doc_texts) if query.candidates is None else len(query.candidates)) - len(
                query.excluded
            )
            excluded = set(query.excluded)
            m = sum(g > 0 and idx not in excluded for idx, g in query.gold.items())
            expectations.append(chance(n, m, task.metric))
            counts.append(m)
            if query.candidates is not None:
                pool = [i for i in query.candidates if i not in excluded]
                ids = [task.doc_ids[i] for i in pool]
                grades = [query.gold.get(i, 0) for i in pool]
                # Deliberate exact ties in a multilevel run with no access to judgments.
                scores = np.asarray([sha256(task.doc_texts[i].encode()).digest()[0] % 4 for i in pool])
                parity.append(_parity(evaluator, ids, grades, scores, task.metric))
        if task.kind == "retrieval":
            # Validate the TREC reducer on a complete corpus with a deep tie and a
            # second fully graded score group at the top; keep memory bounded.
            q = task.queries[0]
            exc = set(q.excluded)
            indices = [i for i in range(len(task.doc_ids)) if i not in exc]
            ids = [task.doc_ids[i] for i in indices]
            grades = [q.gold.get(i, 0) for i in indices]
            scores = np.zeros(len(ids))
            pos = np.flatnonzero(grades)
            scores[np.unique(np.r_[np.arange(6), pos])] = 1.0
            parity.append(_parity(evaluator, ids, grades, scores, task.metric))
        result[name] = {
            "queries": len(counts),
            "positives": sum(counts),
            "zero_ideal": counts.count(0),
            "chance_query_macro": float(np.mean(expectations)),
            "trec_parity_queries": len(parity),
            "max_trec_error": max(parity),
        }
    if abs(result["RuBQReranking"]["chance_query_macro"] - 0.1823031986844311) > 1e-10:
        raise ValueError("RuBQ tie-neutral random reference mismatch")
    if result["MIRACLReranking"]["zero_ideal"] != 250:
        raise ValueError("Unexpected MIRACL reranking ideal")
    return result


def debiased_cka(left, right):
    """Normalized unbiased HSIC, using zero diagonals and U-centering."""
    if left.shape != right.shape or len(left) < 4:
        return None

    def center(k):
        a = np.array(k, dtype=np.float64, copy=True)
        np.fill_diagonal(a, 0)
        n = len(a)
        sums = a.sum(axis=1)
        a -= (sums[:, None] + sums[None, :]) / (n - 2)
        a += sums.sum() / ((n - 1) * (n - 2))
        np.fill_diagonal(a, 0)
        return a

    a, b = center(left), center(right)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / norm) if norm > 1e-12 else None


def geometry_audit(tasks, work, models):
    from .task_features import iter_geometry
    from .task_models import model_vectors

    result = {}
    for name, task in tasks.items():
        selected = sorted(
            (q.qid for q in task.queries),
            key=lambda i: sha256(("geometry-diagnostic-v1/" + i).encode()).digest(),
        )[:24]
        pools = list(iter_geometry(task, work, selected))
        if {qid for qid, _, _ in pools} != set(selected):
            raise ValueError("Incomplete geometry diagnostic sample")
        result[name] = {}
        for model in models:
            vectors, doc_rows, _ = model_vectors(task, work, model)
            rows = {}
            for qid, idx, lex in pools:
                v = np.asarray(vectors[np.asarray(doc_rows)[idx]], dtype=np.float64)
                v /= np.maximum(1e-30, np.linalg.norm(v, axis=1, keepdims=True))
                gram = v @ v.T
                seed = int.from_bytes(sha256(qid.encode()).digest()[:4], "big")
                perm = np.random.default_rng(seed).permutation(len(idx))
                rows[qid] = {
                    "n": len(idx),
                    "cka": debiased_cka(lex, gram),
                    "permuted": debiased_cka(lex, gram[np.ix_(perm, perm)]),
                }
            matched = [x for x in rows.values() if x["cka"] is not None and x["permuted"] is not None]
            result[name][model] = {
                "covered": len(matched),
                "queries": rows,
                "mean_cka": float(np.mean([x["cka"] for x in matched])) if matched else None,
                "mean_permuted": float(np.mean([x["permuted"] for x in matched])) if matched else None,
            }
    return result
