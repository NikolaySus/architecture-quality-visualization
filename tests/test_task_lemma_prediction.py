from copy import deepcopy

import numpy as np
import pytest

from research.rumteb_benchmark_selection.task_lemma_prediction import (
    aggregate_interval, ceiling, diagnostic, losses, matrices,
)


def row(i, *, split="dev"):
    return dict(group=f"{split}{i}", split=split, pool_size=45, qlen=3+i%4, doclen_mean=12+i,
                nrel=1, ceiling=1., form=(i%3)/3, lemma=(i%4)/4, kind="retrieval", metric="ndcg_at_10",
                targets={m: ((i+j)%6)/6 for j, m in enumerate(("A", "B", "C"))})


def test_partial_and_unreachable_ceilings_apply_to_both_forecasts():
    partial = ceiling("ndcg_at_10", 1, 1)
    assert partial == pytest.approx(1/(1+1/np.log2(3)))
    rows = [dict(form=.1, lemma=.5, ceiling=partial), dict(form=0., lemma=0., ceiling=0.)]
    p0, p1 = matrices(rows, [0., .5, 1.])
    assert np.allclose(p0[0], [.1, (.1+partial)/2, partial])
    assert np.allclose(p1[0], [.3, (.3+partial)/2, partial])
    assert np.all(p0[1] == 0) and np.all(p1[1] == 0)
    with pytest.raises(ValueError, match="achievable"):
        matrices([dict(form=.1, lemma=.8, ceiling=partial)], [.5])


def test_endpoint_means_queries_before_absolute_error():
    rows = [{"group": x, "ceiling": 1.} for x in ("x", "x", "b", "c")]
    y = np.array([[0., 1.], [1., 0.], [0., 1.], [1., 0.]])
    p0, p1 = 1-y, y*.8
    summary = losses(rows, y, p0, p1, ["a", "b"])
    assert summary["groups"] == 3
    assert summary["gain"] == pytest.approx(-.1)
    assert summary["query_base"] == 1.
    assert summary["query_aug"] == pytest.approx(.1)


def test_group_resampling_keeps_paired_encoders_and_query_multiplicity():
    groups = ["c", "c", "a", "b"]
    y = np.array([[.1, .8], [.9, .2], [.4, .3], [.55, .7]])
    p0, p1 = y+.07, y+.02
    spec = {"replicates": 1200, "seed": 19, "comparisons": 4, "family_alpha": .05}
    got = aggregate_interval(groups, y, p0, p1, spec)
    assert got == pytest.approx({"lo": .05, "hi": .05})
    assert aggregate_interval(groups, y, p0, p0, spec) == {"lo": 0., "hi": 0.}


def test_left_out_model_and_external_targets_cannot_affect_its_forecast():
    models = ["A", "B", "C"]
    skills = {m: {"skill": i/3} for i, m in enumerate(models)}
    training = [row(i) for i in range(20)]
    testing = [row(i, split="external") for i in range(5)]
    base, aug = diagnostic(training, testing, skills, models)
    mutated = deepcopy(training)
    for r in mutated:
        r["targets"]["A"] = 1-r["targets"]["A"]
    no_labels = [{k:v for k,v in r.items() if k != "targets"} for r in testing]
    altered = diagnostic(mutated, no_labels, skills, models)
    np.testing.assert_array_equal(base[:, 0], altered[0][:, 0])
    np.testing.assert_array_equal(aug[:, 0], altered[1][:, 0])
    with pytest.raises(ValueError, match="training boundary"):
        diagnostic(training, [dict(testing[0], group=training[0]["group"])], skills, models)
