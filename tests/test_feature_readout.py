import pytest

from research.model_representation.comparison import BASE
from research.model_representation.feature_readout import controls, direct_forecasts, feature_row, reference_percentile


TASK = {"chance": .02, "bm25": .25, "bm25_squared": .15, "ceiling": .9}


def example(g, w):
    return {"signals":{"graph":g, "weights":(w+1)/2, "near":.75, "far":1., "weight_rank":.4},
            "ranks":dict.fromkeys(BASE, .5)}


def test_equal_static_score_and_ranks_can_yield_different_numeric_forecasts():
    first, second = example(.25,.5), example(.5,.25)
    assert controls(first, TASK, [.2,.3,.4]) == controls(second, TASK, [.2,.3,.4])
    assert direct_forecasts(first, TASK)["direct"] < direct_forecasts(second, TASK)["direct"]


def test_five_percentiles_retain_their_roles_and_can_lower_or_raise_quality():
    a, b = example(.5,.5), example(.5,.5)
    a["ranks"].update(params=1., layer_l2=0.)
    b["ranks"].update(params=0., layer_l2=1.)
    assert sum(a["ranks"].values()) == sum(b["ranks"].values())
    assert direct_forecasts(a,TASK)["direct"] > direct_forecasts(b,TASK)["direct"]
    assert direct_forecasts(example(0,1),TASK)["direct"] == TASK["chance"]
    assert direct_forecasts(example(1,1),TASK)["direct"] > TASK["bm25"]
    neutral = direct_forecasts(example(.5,.7), TASK)
    assert neutral["no_ranks"] == neutral["direct"]


def test_reference_ranks_ties_and_external_inputs_use_only_frozen_values():
    ref = [10,20,20,40]
    assert [reference_percentile(x,ref) for x in (1,10,20,30,50)] == [0,.125,.5,.75,1.]
    s = dict.fromkeys(BASE, 20)
    assert feature_row(s, {k:ref for k in BASE}) == {"signals":s, "ranks":dict.fromkeys(BASE,.5)}
    with pytest.raises(ValueError):
        reference_percentile(float("nan"),ref)
