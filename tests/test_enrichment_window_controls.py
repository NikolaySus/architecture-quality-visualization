from pathlib import Path
from types import SimpleNamespace

import numpy as np

from research.language_resources.enrichment_window_controls import _covered_scores, _statistics, window_controls


def test_matched_margins_keep_pairwise_fallback_and_distinguish_missing_windows():
    directed = np.array([[1., 0.], [.6, .8], [0., 1.], [.8, .6]])
    data = {i: (np.array([feature]), np.array([[ppmi, plmi]]), np.array([support]))
            for i, feature, ppmi, plmi, support in
            [(0, 0, .5, .75, 20), (1, 0, .4, .8, 10), (2, 1, 1., 1., 50)]}
    triples = [(0, 1, 2), (0, 2, 3)]
    scores, bins, available = _covered_scores(triples, directed, data, 1)
    # The common cell has ten supporting units. The interpolation weight is .5 * 10²/(10²+100).
    np.testing.assert_allclose(scores[0], [.6, .75*.8, .6+.25*(.75*.8-.6)])
    assert scores[1, 0] == scores[1, 2] == -.8
    assert np.isnan(scores[1, 1])
    np.testing.assert_array_equal(bins, [10, 0])
    np.testing.assert_array_equal(available, [True, False])
    ppmi, _, _ = _covered_scores(triples, directed, data, 0)
    assert ppmi[0, 1] == .5*.4


def test_cluster_bootstrap_ties_and_empty_strata_are_reproducible():
    margins = np.asarray([[1., 1., 1.], [1., -1., 0.], [0., 1., 1.], [-1., 0., 0.]])
    groups = [0, 0, 1, 1]
    result = _statistics(margins, groups)
    assert result == _statistics(margins, groups)
    assert result["anchor_groups"] == 2
    assert result["win_rate_half_ties"] == {"directed_ud": .625, "window": .625, "combined": .75}
    assert result["paired_gain_ci"]["window"] == [-.5, .5]
    assert _statistics(margins[:1], groups[:1])["paired_gain_ci"] == {"window": None, "combined": None}
    assert _statistics(margins[:0], []) == {"triplets": 0, "anchor_groups": 0}


def test_stage_with_no_hj_choice_abstains(tmp_path):
    result = window_controls(SimpleNamespace(root=Path(tmp_path)), {"id": "test"}, tmp_path)
    assert result["status"] == "unavailable"
