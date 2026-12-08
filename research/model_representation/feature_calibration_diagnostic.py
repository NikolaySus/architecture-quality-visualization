"""Supervised donor-only controls on G/W and the five separate frozen-reference ranks.

Evaluate one task per call. Rows have {"signals": comparison.signals(...),
"ranks": {base_name: frozen_mid_ecdf, ...}}. Supply existing panel rows on both sides for
LOFO, or supply the new cohort only as test_rows. No test target or test-side fitted
normalization is used. These auxiliary ridge forecasts are independent of the fixed operator.
"""

from collections import Counter

import numpy as np

from .comparison import BASE, _ridge


G = ("graph", "word_fraction", "context", "role_prefix", "mean_pool")
W = ("weights", "weight_rank", "attn_rms", "ffn_rms")


def _inputs(rows):
    gw, responses, ranks, raw = [], [], [], []
    for row in rows:
        s, r = row["signals"], row["ranks"]
        if set(r) != set(BASE):
            raise ValueError("Supply one frozen-reference percentile for each of the five baselines")
        magnitudes = np.array([s[k] for k in BASE], dtype=float)
        if s["context"] < 0 or np.any(magnitudes < 0):
            raise ValueError("Negative context length or baseline magnitude")
        gw.append([np.log1p(s[k]) if k == "context" else s[k] for k in G + W])
        responses.append([s["near"], s["far"]])
        raw.append(np.log1p(magnitudes))
        ranks.append([r[k] for k in BASE])
    if not gw:
        raise ValueError("Empty feature panel")
    gw, responses, ranks, raw = (np.asarray(v, dtype=float) for v in (gw, responses, ranks, raw))
    if any(not np.all(np.isfinite(v)) for v in (gw, responses, ranks, raw)) or np.any((ranks < 0) | (ranks > 1)):
        raise ValueError("Non-finite features or reference rank outside [0,1]")
    return {"gw": gw, "ranks": ranks, "gw_ranks": np.column_stack((gw, ranks)),
            "gw_responses": np.column_stack((gw, responses)),
            "gw_responses_ranks": np.column_stack((gw, responses, ranks)),
            "gw_raw": np.column_stack((gw, raw))}


def _families(values, n):
    result = list(values)
    if len(result) != n or any(not isinstance(f, str) or not f.strip() for f in result):
        raise ValueError("Specify one nonempty family ID per model")
    return np.asarray(result)


def diagnostic(train_rows, targets, families, test_rows, test_families):
    """Fit alpha=1 ridge with one unit of weight per donor family; return predictions in test order.

    Each cohort gets the same features, rank reference and rules. For a given test family
    all relatives are removed from the donor pool before standardization, centering or fitting.
    The intercept is the donor-family-weighted mean, the constant rule for squared loss.
    """
    train, test = _inputs(train_rows), _inputs(test_rows)
    n, m = len(train["gw"]), len(test["gw"])
    donor, held = _families(families, n), _families(test_families, m)
    y = np.asarray(targets, dtype=float)
    if y.shape != (n,) or not np.all(np.isfinite(y) & (0 <= y) & (y <= 1)):
        raise ValueError("One finite donor target in [0,1] required per training row")
    predictions = {k: np.empty(m) for k in ("intercept", *train)}
    folds = []
    for family in sorted(set(held)):
        keep, score = donor != family, held == family
        counts = Counter(donor[keep])
        if not counts:
            raise ValueError(f"No independent donor family for {family}")
        w = np.array([1 / counts[f] for f in donor[keep]])
        predictions["intercept"][score] = np.average(y[keep], weights=w)
        for k in train:
            predictions[k][score] = _ridge(train[k][keep], test[k][score], y[keep], w)
        folds.append({"held_family": str(family), "test_indices": np.flatnonzero(score).tolist(),
                      "donor_indices": np.flatnonzero(keep).tolist(), "donors_by_family": dict(sorted(counts.items()))})
    return {"predictions": {k: x.tolist() for k, x in predictions.items()}, "folds": folds}
