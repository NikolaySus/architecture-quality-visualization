"""Direct numerical operators on measured G/W features and five separate reference percentiles."""

from bisect import bisect_left, bisect_right
from math import isfinite

from .comparison import BASE, predictions


def reference_percentile(x, reference):
    """Mid-distribution at x, including ties, on a fixed unlabelled reference."""
    if not reference or not isfinite(x):
        raise ValueError("Expected a finite measurement and a populated reference")
    return (bisect_left(reference, x) + bisect_right(reference, x)) / (2 * len(reference))


def feature_row(signal, reference):
    return {"signals": signal, "ranks": {k: reference_percentile(signal[k], reference[k]) for k in BASE}}


def direct_forecasts(row, task):
    """Predict absolute quality from two static evidence channels, with fixed task and size modulation."""
    s, r = row["signals"], row["ranks"]
    chance, bm25, ceiling, second = (task[k] for k in ("chance", "bm25", "ceiling", "bm25_squared"))
    if not (0 <= chance <= bm25 <= ceiling <= 1 and bm25**2 - 1e-12 <= second <= bm25 + 1e-12):
        raise ValueError("Incompatible chance, BM25 or task moments")
    if set(r) != set(BASE) or any(not 0 <= v <= 1 for v in [*r.values(), *(s[k] for k in
                                                   ("graph", "weights", "near", "far", "weight_rank"))]):
        raise ValueError("Invalid model measurements")
    g = s["graph"]
    w, near, far = (max(0., 2*s[k]-1) for k in ("weights", "near", "far"))
    lexical_weight = min(1., second / bm25) if bm25 else 0.
    size = .5 + .5*(r["params"] + (r["blocks"] + r["flops"])/2)
    weight_norms = .5 + .5*(r["l2"] + r["layer_l2"])

    def estimate(lexical, semantic, a, b):
        strength = lexical_weight * lexical * a + (1-lexical_weight) * semantic * b
        return min(ceiling, max(0., chance + 2*(bm25-chance)*strength))

    return {"direct": estimate(g, g*w, size, weight_norms),
            "no_ranks": estimate(g, g*w, 1., 1.),
            "ranks_only": estimate(.5, .25, size, weight_norms),
            "ungated": estimate(g, w, size, weight_norms),
            "deep_weights": estimate(g, g*(w+s["weight_rank"])/2, size, weight_norms),
            "with_probes": estimate((g+far)/2, g*(w+near)/2, size, weight_norms),
            "chance": chance, "bm25": bm25}


def controls(row, original_task, static_reference):
    """Historical numerical forecasts and one ordering comparator; the latter is excluded from MAE."""
    old = predictions(row["signals"], original_task)["static"]
    baseline_rank = sum(row["ranks"][k] for k in BASE) / len(BASE)
    old_baseline = original_task["bm25"] + (original_task["ceiling"]-original_task["bm25"])*baseline_rank
    # Use integer midrank counts so ties in the historical comparator survive summation.
    n = len(static_reference)
    base_counts = sum(round(2*n*row["ranks"][k]) for k in BASE)
    static_count = bisect_left(static_reference, old) + bisect_right(static_reference, old)
    borda = (len(BASE)*static_count + base_counts)/(4*n*len(BASE))
    return {"legacy_fusion": (old+old_baseline)/2, "legacy_static": old,
            "borda_order": borda}
