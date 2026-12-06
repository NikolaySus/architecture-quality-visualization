from pathlib import Path

import pytest

from research.language_resources.storage import digest_file, read_json
from research.language_resources.tensor_pipeline import prepare_tensor
from test_language_resources import built


def test_tensor_pipeline_keeps_active_generation_and_reproduces_files(built):
    workspace, _, _, generation = built
    pointer = workspace.root / "current.json"
    original = (digest_file(pointer), digest_file(workspace.database()))
    before = set((workspace.root / "warehouse").iterdir())
    result = prepare_tensor(workspace)
    report = read_json(Path(result["report"]))
    assert report["generation"] == generation["id"]
    assert report["total_bytes"] == sum(report["bytes"].values())
    assert report["leaf_view"]["partition_verified"]
    folder = workspace.root / "tensor"
    hashes = {p: digest_file(p) for p in folder.rglob("*") if p.is_file()}
    assert report["total_bytes"] == sum(p.stat().st_size for p in hashes) + workspace.database().stat().st_size
    assert prepare_tensor(workspace) == result
    assert hashes == {p: digest_file(p) for p in folder.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        prepare_tensor(workspace, max_bytes=report["total_bytes"] - 1)
    assert original == (digest_file(pointer), digest_file(workspace.database()))
    assert set((workspace.root / "warehouse").iterdir()) == before
