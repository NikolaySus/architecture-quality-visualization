import pytest

from research.language_resources import enrichment
from research.language_resources.enrichment_comparison import comparison, combine
from research.language_resources.storage import digest_file
from research.language_resources.tensor_pipeline import prepare_tensor
from test_language_resources import built


def test_replay_recovery_and_atomic_publication(built, monkeypatch):
    workspace, _, _, gen = built
    prepare_tensor(workspace)
    pointer = workspace.root / "current.json"
    original = (digest_file(workspace.database()), digest_file(pointer))
    inputs = enrichment._inputs(workspace, gen)
    baseline = enrichment.run_stage(workspace, gen, 0, inputs)

    def build(workspace, generation, stage, directory):
        (directory / "matrix.bin").write_bytes(b"coordinate")
        return {"stage": stage, "status": "ok", "decision": "accept", "accepted_support": [[10,None]],
                "artifacts": ["matrix.bin"], "metrics": {"test": {"gain": .1}}}

    monkeypatch.setattr(enrichment, "_build", build)
    package = enrichment.run_stage(workspace, gen, 2, inputs)
    packages = {0: baseline, 2: package}
    report = workspace.root / "analysis" / "report.json"
    report.write_text("{}", encoding="utf-8")
    active = enrichment._publish(workspace, gen, packages, report)
    original_publication = digest_file(active)
    assert enrichment.active_enrichment(workspace)[2]["accepted_support"] == [[10,None]]
    assert (enrichment.active_enrichment(workspace)[2]["directory"] / "matrix.bin").read_bytes() == b"coordinate"
    monkeypatch.setattr(enrichment, "_build", lambda *args: pytest.fail("verified stage rebuilt"))
    assert enrichment.run_stage(workspace, gen, 2, inputs) == package
    enrichment._publish(workspace, gen, packages, report)
    assert digest_file(active) == original_publication
    monkeypatch.setattr(enrichment, "MAX_BYTES", 1)
    with pytest.raises(ValueError, match="лимит"):
        enrichment._publish(workspace, gen, packages, report)
    assert digest_file(active) == original_publication
    monkeypatch.setattr(enrichment, "MAX_BYTES", 50_000_000_000)
    monkeypatch.setattr(enrichment, "_build", build)
    (package[0] / "matrix.bin").write_bytes(b"damaged research file")
    assert enrichment.run_stage(workspace, gen, 2, inputs) == package
    assert list(package[0].parent.glob("invalid-*"))
    assert (enrichment.active_enrichment(workspace)[2]["directory"] / "matrix.bin").read_bytes() == b"coordinate"
    assert original == (digest_file(workspace.database()),digest_file(pointer))


def test_ablations_masks_and_model_scope():
    triplets = [{"id": str(i), "split": "control", "group": str(i), "phenomenon": "order",
                 "anchor":"Анна видит Олю", "positive":"Олю видит Анна", "negative":"Кот спит"}
                for i in range(3)]
    channels = {1: {"0": 1., "1": .1, "2": None}, 2: {"0": -.2,"1": None,"2": 0.}}
    responses = [{"model":model,"triplet_id":row["id"],"margin":float(row["id"])*.25}
                 for model in ("a","b","c") for row in triplets]
    result = comparison(triplets, channels, {1:"accept", 2:"inconclusive"}, responses)
    metrics = result["metrics"]["control"]
    assert metrics["final"] == metrics["without_2"]
    assert metrics["baseline"]["full"] == metrics["without_1"]["full"]
    assert metrics["1_alone"]["common_all"]["covered"] == 1
    assert metrics["1_previous"]["matched_models"]["a"]["n"] == metrics["1_alone"]["matched_models"]["a"]["n"] == 2
    assert metrics["2_alone"]["full"]["covered"] == 2
    assert combine(["2"], [channels[1], channels[2]])["2"] == 0
    with pytest.raises(ValueError, match="отклики"):
        comparison(triplets,channels,{1:"accept",2:"inconclusive"},responses[:-1])


def test_rare_statistical_evidence_after_mixing():
    # A fully normalized channel maximally opposed to the old ranking.
    base, new = {"x": 1.}, {"x": -1.}
    margins = [combine(["x"], [base,new], [None,{"x":n}])["x"] for n in [0,1,2,10,100]]
    assert margins[0] == 1.
    assert 0 < margins[1] - margins[2] < .06
    assert .92 < margins[2] < margins[1] < 1.
    assert margins[2] > margins[3] > margins[4]
    assert combine(["x"], [base,{"x":None}], [None,{"x":0}])["x"] == 1.


def test_only_accepted_support_contributes():
    rows = {str(n): {"margin": .5, "support": n} for n in (0, 1, 2, 3, 30)}
    selected = enrichment._applicable_probes(rows, {"decision":"accept","accepted_support":[[1,2],[30,None]]})
    assert [k for k,v in selected.items() if v["margin"] is not None] == ["1","2","30"]
    assert rows["0"]["margin"] == .5
