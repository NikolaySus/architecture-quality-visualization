import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from research.model_representation import panel


def test_binary_hashes_and_git_blob_prefix(tmp_path):
    path = tmp_path / "sample"
    path.write_bytes(b"abc")
    assert panel._matches(path, 3, hashlib.sha256(b"abc").hexdigest())
    assert panel._matches(path, 3, hashlib.sha1(b"blob 3\0abc").hexdigest())
    assert not panel._matches(path, 3, hashlib.sha1(b"abc").hexdigest())
    assert not panel._matches(path, 2, hashlib.sha256(b"abc").hexdigest())


def test_model_inputs_are_label_free_and_partial_snapshot_fails_closed(tmp_path, monkeypatch):
    work = tmp_path / "work"
    source = tmp_path / "registry.json"
    item = dict(revision="a"*40, family="same-parent", files={"config.json":[2, hashlib.sha256(b"{}").hexdigest()]},
                prompts={"query":"", "passage":""}, pooling="cls", prior_encoder=False, training_disclosure=[],
                targets={"example":["b"*64, "upstream-sha", "1.0", "example_score"]})
    source.write_text(json.dumps({"models":{"org/checkpoint":item}}))
    monkeypatch.setattr(panel, "REGISTRY", source)
    directory, _ = panel._directories(work, "org/checkpoint", item)
    directory.mkdir(parents=True)
    assert not panel.panel_models(work, available_only=True)
    with pytest.raises(FileNotFoundError):
        panel.panel_models(work)
    (directory / "config.json").write_bytes(b"{}")
    (directory / "verified.json").write_text(json.dumps({"manifest":panel._content(item)}))
    rows = panel.panel_models(work)
    assert len(rows) == 1
    assert rows[0]["model_id"] == "org/checkpoint" and rows[0]["path"] == directory
    assert "targets" not in rows[0]
    (directory / "config.json").write_bytes(b"01")
    with pytest.raises(ValueError, match="differs"):
        panel.panel_models(work)


def test_target_uses_pinned_revision_task_metric_and_russian_subset(tmp_path):
    data = {"task_name":"Example", "dataset_revision":"ds-1", "mteb_version":"1.0",
            "scores":{"dev":[{"hf_subset":"en","ndcg_at_10":0.1},{"hf_subset":"ru","ndcg_at_10":0.7}]}}
    path = tmp_path / "targets.json"
    path.write_bytes(json.dumps(data).encode())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = [digest,"ds-1","1.0","ndcg_at_10"]
    assert panel._target(path, "Example", ("dev","ru","ndcg_at_10"), receipt) == .7
    with pytest.raises(ValueError, match="task version"):
        panel._target(path, "Example", ("dev","ru","ndcg_at_10"), [digest,"ds-2","1.0","ndcg_at_10"])
    with pytest.raises(ValueError, match="revision"):
        panel._target(path, "Example", ("dev","ru","ndcg_at_10"), ["0"*64,*receipt[1:]])


def test_registered_models_use_common_dataset_axes_and_full_snapshots():
    registry = json.loads(Path(panel.REGISTRY).read_bytes())
    models = registry["models"]
    assert len(models) >= 10 and len({m["family"] for m in models.values()}) >= 6
    assert not (models.keys() & registry["screened_exclusions"].keys())
    for spec in models.values():
        assert len(spec["revision"]) == 40 and set(spec["targets"]) == set(registry["task_axes"])
        assert {"config.json", "1_Pooling/config.json", "modules.json", "tokenizer.json"} <= spec["files"].keys()
        assert len({"model.safetensors", "pytorch_model.bin"} & spec["files"].keys()) == 1
    for task in registry["task_axes"]:
        assert len({m["targets"][task][1] for m in models.values()}) == 1


def test_interrupted_fetch_resumes_under_lock_and_publishes_only_verified_bytes(tmp_path, monkeypatch):
    dest = tmp_path / "model.safetensors"
    part = tmp_path / "model.safetensors.partial"
    part.write_bytes(b"known ")
    data = b"known payload"
    def resume(cmd):
        assert "--continue-at" in cmd and not dest.exists()
        with part.open("ab") as stream:
            stream.write(b"payload")
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(subprocess, "run", resume)
    panel._download("https://unused.example/checkpoint", dest, len(data), hashlib.sha256(data).hexdigest())
    assert dest.read_bytes() == data and not part.exists()
