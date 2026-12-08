from copy import deepcopy
import json

import numpy as np
import pytest

from research.language_resources.storage import atomic_json
from research.model_representation import fusion, panel
from research.model_representation.comparison import BASE


def design():
    rng = np.random.default_rng(5721)
    rules = json.loads(fusion.RULES.read_bytes())
    families = list("aabbccdef")
    rows = []
    for i in range(len(families)):
        s = {k: float(rng.random()) for k in [*BASE, *rules["graph"], *rules["weights"], *rules["responses"]]}
        s["weights"] = (.55, .65, .75)[i % 3]
        s["blocks"] = s["flops"] = i // 2
        rows.append(s)
    tasks = {t: {"bm25": .23+i/15, "ceiling": .95, "bm25_squared": .21+i/19}
             for i,t in enumerate(rules["tasks"])}
    reference, fixed = fusion.fixed_axes(rows, tasks)
    ids = [str(i) for i in range(len(families))]
    labels = {n: {t: float(rng.random()) for t in tasks} for n in ids}
    return {"rules":rules, "signals":rows, "fixed":fixed, "families":families, "ids":ids}, labels, reference


def test_mid_ecdf_with_shared_values_and_immutable_external_reference():
    ref = {k: [2., 2., 3., 9.] for k in BASE}
    for x, expected in ((0, 0), (2, .25), (2.5, .5), (3, .625), (10, 1.)):
        assert fusion.baseline_quantile(dict.fromkeys(BASE, x), ref) == expected
    signal = dict.fromkeys(BASE, 2)
    signal.update(graph=1., weights=1., near=.5, far=.5)
    q = fusion.absolute_scores(signal, {"bm25": .2, "ceiling": .8, "bm25_squared": .08}, ref)
    assert q["base"] == pytest.approx(.35)
    assert q["gw_plus"] == pytest.approx((.8+.35)/2)
    assert q["gw_responses_plus"] == pytest.approx((.2+.35)/2)
    assert all(v == [2., 2., 3., 9.] for v in ref.values())


def test_borda_uses_equal_blocks_ties_and_no_numeric_error_for_ranks():
    data, labels, _ = design()
    t = data["rules"]["tasks"][0]
    x = data["fixed"][t]["fixed_rank"]
    base = np.mean([x[k] for k in BASE], axis=0)
    np.testing.assert_allclose(x["base"], base)
    for arm in fusion.ARMS:
        np.testing.assert_allclose(x[arm + "_plus"], (np.array(x[arm])+base)/2)
    out = fusion.compare(data, labels)
    for task in data["rules"]["tasks"]:
        assert "mae" not in out["tasks"][task]["fixed_rank"]["gw_plus"]
        for mode in ("fixed_quality", "ridge"):
            stat = out["tasks"][task][mode]
            e = out["effects"][mode]["gw_plus"]["mae"][task]
            assert e["estimate"] == pytest.approx(stat["gw"]["mae"] - stat["gw_plus"]["mae"])
            assert len(e["leave_one_family_out"]) == 6
    assert fusion._critical_t(8) == pytest.approx(2.306004, abs=1e-6)
    assert "Проверка отдельных базовых методов" in fusion.render(out)


def test_crossfit_and_refitted_jackknife_exclude_all_related_models():
    data, labels, _ = design()
    before = fusion.compare(data, labels)
    changed = deepcopy(labels)
    for i in ("0", "1"):
        changed[i] = {k: 1. - v for k, v in changed[i].items()}
    after = fusion.compare(data, changed)
    for t in data["rules"]["tasks"]:
        for k in before["predictions"][t]["ridge"]:
            assert before["predictions"][t]["ridge"][k][:2] == after["predictions"][t]["ridge"][k][:2]
        omitted = lambda d: d["effects"]["ridge"]["gw_plus"]["mae"][t]["leave_one_family_out"]["a"]
        assert omitted(before) == omitted(after)
    assert before["predictions"] != after["predictions"]


def test_fusion_freeze_fails_before_opening_any_label_and_offline_replay(tmp_path, monkeypatch):
    data, labels, _ = design()
    n = []
    monkeypatch.setattr(fusion, "_inputs", lambda work: data)
    monkeypatch.setattr(panel, "quality_targets", lambda ids, work: (n.append(tuple(ids)), labels)[1])
    with pytest.raises(ValueError, match="fusion-freeze"):
        fusion.evaluate(tmp_path)
    key = fusion.freeze(tmp_path)["fusion_freeze"]
    assert not n
    output = fusion.evaluate(tmp_path)
    assert output == fusion.evaluate(tmp_path)
    assert len(n) == 2
    path = tmp_path / "model_representation/fusion/freezes" / (key + ".json")
    atomic_json(path, {"wrong": True})
    with pytest.raises(ValueError, match="have changed"):
        fusion.evaluate(tmp_path)
    assert len(n) == 2
