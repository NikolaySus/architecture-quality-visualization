from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.language_resources import enrichment_probes as probes


def test_frozen_probe_bank_has_disjoint_scene_groups_and_valid_spans():
    bank = probes.probe_bank()
    assert sha256(probes._serialize(bank)).hexdigest() == "f88e13e9fc1722b1dff767297e04547999f69cb0de048862342d4a17a026f424"
    triplets = bank["triplets"]
    assert len({r["id"] for r in triplets}) == len({r["group"] for r in triplets}) == 36
    counts = Counter((r["split"], r["phenomenon"]) for r in triplets)
    assert len(counts) == 12 and set(counts.values()) == {3}
    for row in triplets:
        assert len({row[k] for k in probes.ROLES}) == 3
        for role in probes.ROLES:
            start, end = row["focus"][role]
            assert 0 <= start < end <= len(row[role])
            assert "[" not in row[role] and "]" not in row[role]


def test_prepare_probes_works_without_graph_and_reuses_verified_artifacts(tmp_path, monkeypatch):
    invocations = []
    monkeypatch.setattr(probes, "_runtime", lambda root: Path("python"))
    monkeypatch.setattr(probes, "_model_files", lambda root, spec: None)

    def worker(argv, env, check):
        assert env["HF_HUB_OFFLINE"] == "1" and check
        package = Path(argv[-1])
        bank = probes._read(package / "bank.json")
        invocations.append(len(bank["triplets"]))
        rows = [{"triplet_id": t["id"], "model": model["model"]}
                for model in probes.MODELS for t in bank["triplets"]]
        (package / "responses.json").write_text(json.dumps({
            "responses": rows, "models": [{"repeat_max_abs_error": 0} for _ in probes.MODELS]}), encoding="utf8")

    monkeypatch.setattr(probes.subprocess, "run", worker)
    workspace = SimpleNamespace(root=tmp_path)
    first = probes.prepare_probes(workspace)
    assert probes.prepare_probes(workspace) == first
    assert invocations == [36] and first["response_count"] == 108
    assert not (tmp_path / "current.json").exists()
    Path(first["responses_path"]).write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="integrity"):
        probes.prepare_probes(workspace)


def test_checkpoints_pin_published_weight_hashes_and_module_configs():
    for model in probes.MODELS:
        assert len(bytes.fromhex(model["revision"])) == 20
        files = model["files"]
        assert len(bytes.fromhex(files["model.safetensors"]["lfs_sha256"])) == 32
        assert files["model.safetensors"]["bytes"] > 100_000_000
        assert {"config.json", "tokenizer.json", "1_Pooling/config.json", "modules.json"} <= files.keys()
