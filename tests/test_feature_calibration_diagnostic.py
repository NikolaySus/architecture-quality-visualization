from copy import deepcopy

import numpy as np
import pytest

from research.model_representation.comparison import BASE, _ridge
from research.model_representation.feature_calibration_diagnostic import G, W, diagnostic


def row(ranks, feature=0.):
    signals = {k: feature for k in (*G, *W, "near", "far")}
    signals.update(dict.fromkeys(BASE, 5.))
    return {"signals": signals, "ranks": dict(zip(BASE, ranks, strict=True))}


def test_separate_rank_columns_instead_of_mean_reference_rank_or_raw_magnitudes():
    rows = [row(v) for v in [[.1,.9,.5,.5,.5], [.2,.8,.5,.5,.5], [.8,.2,.5,.5,.5], [.9,.1,.5,.5,.5]]]
    targets = [.1,.2,.8,.9]
    test = [row([.3,.7,.5,.5,.5]), row([.7,.3,.5,.5,.5])]
    result = diagnostic(rows, targets, list("abcd"), test, ["new", "new"])["predictions"]
    assert result["gw_raw"] == result["gw"] == result["intercept"] == [.5, .5]
    assert result["ranks"][0] < result["ranks"][1]
    x = np.array([[r["ranks"][k] for k in BASE] for r in rows])
    t = np.array([[r["ranks"][k] for k in BASE] for r in test])
    expected = _ridge(x, t, np.array(targets), np.ones(len(rows)))
    for name in ("ranks", "gw_ranks", "gw_responses_ranks"):
        np.testing.assert_allclose(result[name], expected)


def test_lofo_rejects_family_leakage_in_labels_and_preprocessing_and_weights_families_equally():
    rows = [row([v/10]*5, v) for v in range(6)]
    y = [.1,.2,.4,.5,.75,.9]
    groups = ["a", "a", "b", "b", "b", "c"]
    lofo = diagnostic(rows, y, groups, rows, groups)
    assert lofo["predictions"]["intercept"][0] == pytest.approx((np.mean(y[2:5])+y[5])/2)
    assert lofo["folds"][0]["donor_indices"] == [2,3,4,5]
    other_rows, other_y = deepcopy(rows), list(y)
    other_rows[:2] = [row([1.]*5, 1e5), row([0.]*5, 0)]
    other_y[:2] = [1.,0.]
    changed = diagnostic(other_rows, other_y, groups, rows[:2], groups[:2])
    repeated = diagnostic(rows + rows[2:5], y + y[2:5], groups + ["b"]*3, rows[:2], groups[:2])
    for name in lofo["predictions"]:
        assert changed["predictions"][name] == pytest.approx(lofo["predictions"][name][:2])
        assert repeated["predictions"][name] == pytest.approx(lofo["predictions"][name][:2])


def test_explicit_donor_and_feature_contract():
    rows = [row([.5]*5)]
    with pytest.raises(ValueError, match="No independent donor"):
        diagnostic(rows, [.5], ["x"], rows, ["x"])
    with pytest.raises(ValueError, match="reference rank"):
        diagnostic(rows, [.5], ["x"], [row([1.1]*5)], ["y"])
