import numpy as np
import pytest

from research.model_representation.comparison import _rank_axes, diagnostic, predictions, spearman
from research.model_representation.probes import distractors, response_profile


def test_task_moments_reproduce_query_by_query_operator_including_empty_pools():
    s = np.array([0., .2, .9, .4, 0., .3])
    u = np.array([0., 1., 1., 1., 0., 1.])
    sig = {"graph": .8, "weights": .75, "near": .66, "far": .91}
    task = {"bm25":s.mean(), "bm25_squared":(s**2).mean(), "ceiling":u.mean()}
    p = predictions(sig, task)
    v = np.divide(s, u, out=np.zeros_like(s), where=u > 0)
    assert p["functional"] == pytest.approx((s+(u-s)*((1-v)*.32+v*.82)).mean())
    assert p["static"] == pytest.approx((s+(u-s)*.4).mean())


def test_bootstrap_tau_b_is_literal_repeated_model_statistic_even_with_ties():
    a, y = np.array([1., 1., 3., 4.]), np.array([4., 2., 2., 1.])
    ix = np.triu_indices(4,1)
    for w in ([1,1,1,1], [3,0,1,2]):
        w = np.asarray(w)
        v = w[ix[0]] * w[ix[1]]
        got = _rank_axes(np.array([a]), y, ix, v[np.newaxis, :])[0,0]
        first, second = np.repeat(a, w), np.repeat(y, w)
        i,j = np.triu_indices(len(first), 1)
        dx, dy = np.sign(first[i]-first[j]), np.sign(second[i]-second[j])
        assert got == pytest.approx(sum(dx*dy) / np.sqrt(sum(dx!=0)*sum(dy!=0)))
    assert spearman([2,2,2], [2,3,1]) == 0
    assert spearman([2,2,1], [4,4,0]) == pytest.approx(1)


def test_entire_held_family_cannot_influence_its_diagnostic_forecasts():
    families = ["same", "same", "b", "c", "d", "d"]
    keys = "blocks params flops l2 layer_l2 graph word_fraction context role_prefix mean_pool weights weight_rank attn_rms ffn_rms near far".split()
    signals = [dict.fromkeys(keys, i+.2) for i in range(len(families))]
    targets = {"T": np.array([.3,.2,.8,.12,.1,.5])}
    original = diagnostic(signals, targets, families)
    targets["T"][:2] = [.99, .01]
    changed = diagnostic(signals, targets, families)
    for name in original:
        np.testing.assert_array_equal(original[name]["T"][:2], changed[name]["T"][:2])


def test_probe_similarity_invariant_to_rotation_and_bank_order():
    bank = [dict(id=k, anchor=t, positive=p, phenomenon="f")
            for k,t,p in (("b","каменный мост","мост из камня"),("a","мост закрыт","закрыли мост"),
                          ("c","река открыта","открыли реку"))]
    assert distractors(bank) == distractors(bank[::-1])
    a = np.array([[.4,.1],[.3,-.6],[.1,.8]])
    p = np.array([[.05,.1],[.1,-.8],[.03,.8]])
    n = np.array([[-.2,.1],[.12,.7],[-.7,-.12]])
    r = response_profile(bank,a,p,n)
    for orientation in [np.array([[0.,1.],[-1.,0.]]),np.diag([1.,-1.])]:
        after = response_profile(bank,a@orientation,p@orientation,n@orientation)
        assert after["near"] == r["near"] and after["far"] == r["far"]
        for k in r["responses"]:
            assert after["responses"][k]["positive"] == pytest.approx(r["responses"][k]["positive"])
