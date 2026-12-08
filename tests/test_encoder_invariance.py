import numpy as np
import pytest

from research.model_representation.invariance_audit import compare_gauge
from research.model_representation.weights import LEXICAL_TRIPLETS


def test_token_specific_shift_cancels_in_layernorm_with_position_segment_and_affine_terms():
    rng = np.random.default_rng(37)
    words = sorted({word for triples in LEXICAL_TRIPLETS.values() for tri in triples for word in tri})
    row_ids = np.arange(len(words))
    rows = rng.normal(0., .03, size=(len(words), 32))
    ids = {word: [i] for i,word in enumerate(words)}
    contexts = [np.zeros(32), rng.normal(0., .1, 32), rng.normal(0., .1, 32)]
    result = compare_gauge(rows, row_ids, ids, contexts, rng.normal(1., .1, 32), rng.normal(0., .1, 32), 1e-12)
    assert result["original_lexical_win"] != result["shifted_lexical_win"]
    assert result["maximum_first_layernorm_difference"] < 5e-14
    assert result["maximum_centered_row_difference"] < 1e-15
    assert result["maximum_centered_margin_difference"] < 1e-13
    assert result["centered_lexical_win"] == pytest.approx(result["shifted_centered_lexical_win"])
