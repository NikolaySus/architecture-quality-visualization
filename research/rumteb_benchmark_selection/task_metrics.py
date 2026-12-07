"""Binary ruMTEB metrics with exact expectations over ties and separate TREC ordering."""

import numpy as np


DISCOUNT = np.concatenate(([0.], np.cumsum(1 / np.log2(np.arange(2, 12)))))


def metric_from_positive_counts(higher, tied, grades, metric):
    """Evaluate a complete pool from each positive's score group and its size."""
    higher = np.asarray(higher, dtype=np.int64)
    tied = np.asarray(tied, dtype=np.int64)
    grades = np.asarray(grades)
    if (higher.shape != tied.shape or grades.shape != tied.shape
            or np.any(grades != 1) or np.any(higher < 0) or np.any(tied < 1)):
        raise ValueError("Expected one score group per binary positive")
    if metric not in ("ndcg_at_10", "map_at_1000"):
        raise ValueError(f"Unsupported primary metric {metric}")
    if not len(higher):
        return 0.
    if metric == "ndcg_at_10":
        gain = (DISCOUNT[np.minimum(10, higher + tied)] - DISCOUNT[np.minimum(10, higher)]) / tied
        return float(gain.sum() / DISCOUNT[min(10, len(higher))])
    total = 0.
    previous = 0
    for n_higher in np.unique(higher):
        idx = higher == n_higher
        positives = int(idx.sum())
        size = int(tied[idx][0])
        if positives > size or np.any(tied[idx] != size):
            raise ValueError("Inconsistent tie group")
        j = np.arange(1, min(size, 1000 - n_higher) + 1, dtype=float)
        # Conditional on a positive at position j, the preceding j-1 slots
        # contain a hypergeometric draw from the remaining size-1 candidates.
        before = (j-1)*(positives-1)/max(1, size-1)
        total += (positives/size) * ((previous+1+before)/(n_higher+j)).sum()
        previous += positives
    return float(total/len(higher))


def score_query(scores, positive_indices, metric, ids=None):
    """Evaluate after scoring. IDs (or ranks in lexical ID order) only break official ties."""
    scores = np.asarray(scores)
    pos = np.asarray(positive_indices, dtype=np.int64)
    if (scores.ndim != 1 or not np.isfinite(scores).all() or pos.ndim != 1
            or np.any(pos < 0) or np.any(pos >= len(scores)) or len(np.unique(pos)) != len(pos)):
        raise ValueError("Invalid query scores/positive coordinates")
    if ids is not None and len(ids) != len(scores):
        raise ValueError("Document IDs must match scores")
    higher, sizes, official_ranks = [], [], []
    if ids is not None:
        ids = np.asarray(ids)
    for i in pos:
        above = int(np.count_nonzero(scores > scores[i]))
        equal = scores == scores[i]
        size = int(np.count_nonzero(equal))
        higher.append(above)
        sizes.append(size)
        if ids is not None:
            # trec_eval comp_sim_docno breaks equal scores by descending docno.
            cutoff = 10 if metric == "ndcg_at_10" else 1000
            advance = int(np.count_nonzero(ids[equal] > ids[i])) if size > 1 and above < cutoff else 0
            official_ranks.append(above + advance)
    ones = np.ones(len(pos), dtype=np.int64)
    neutral = metric_from_positive_counts(higher, sizes, ones, metric)
    if ids is None:
        official = None
    elif metric == "map_at_1000":
        ranks = 1 + np.sort(official_ranks).astype(float)
        within = ranks <= 1000
        official = float(((np.arange(len(pos))+1)[within]/ranks[within]).sum()/max(1,len(pos)))
    else:
        official = metric_from_positive_counts(official_ranks, ones, ones, metric)
    return {"neutral": neutral, "official": official}


def ranking_metrics(scores, grades, *, metric, ids=None):
    grades = np.asarray(grades)
    if grades.ndim != 1 or len(grades) != len(scores) or not np.isin(grades, [0, 1]).all():
        raise ValueError("These four reference tasks use binary relevance")
    return score_query(scores, np.flatnonzero(grades), metric, ids)
