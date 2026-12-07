import gzip
import json

import pytest

from research.language_resources.storage import atomic_json, digest_file
from research.rumteb_benchmark_selection import task_lemma_panel as panel
from research.rumteb_benchmark_selection.task_cycle import _hash


def candidate(name, values, *, kind="dense", parent=None, opened=True):
    return {"model": {"name": name, "modelType": kind, "openWeights": opened, "adaptedFrom": parent},
            "scoresByTask": dict(zip(panel.TASKS, values, strict=True)), "trainedOnTasks": []}


def test_model_errors_and_documented_lineages():
    rows = [candidate("p/first", [0.5, 0.5, 0.5, 0.5]),
            candidate("p/second", [0, 0, 0, 0], parent="https://huggingface.co/p/first"),
            candidate("q/third", [0.375] * 4), candidate("sparse/x", [0.3] * 4, kind="sparse"),
            candidate("private/x", [0.2, None, None, None], opened=False)]
    pred = {task: {"p0": 0.25, "p1": 0.5} for task in panel.TASKS}
    result = panel._assess(panel._by_model(rows), pred)
    assert result["model_directions"] == {"improved": 1, "worse": 1, "unchanged": 1}
    assert result["by_task"]["RuBQReranking"]["median_ae0"] == 0.25
    assert result["by_task"]["RuBQReranking"]["median_ae1"] == 0.125
    assert result["pooled_cells"]["mean_paired_change"] == 0
    assert result["documented_lineages"]["groups"]["p/first"]["models"] == ["p/first", "p/second"]
    assert result["documented_lineages"]["ungrouped"] == ["q/third"]
    assert result["excluded"]["private/x"]["reasons"] == ["weights_not_marked_open", "incomplete_scores"]
    assert result["excluded"]["sparse/x"]["reasons"] == ["not_dense"]


def test_snapshots_use_russian_subset_and_reject_mismatched_labels(tmp_path):
    row = candidate("org/test", [0.2] * 4)
    atomic_json(tmp_path / "rus_benchmark_scores.json", {"benchmarkName": panel.BENCHMARK, "rows": [row]})
    for task, (subset, split, metric) in panel.TASKS.items():
        data = {"task": {"name": task, "mainScore": metric},
                "rows": [{"model": row["model"], "score": 0.9,
                          "subsetScores": {subset: {split: 0.2}, "de": {split: 0.1}}}]}
        path = tmp_path / (task + "_scores.json")
        atomic_json(path, data)
    models, _ = panel._load_panel(tmp_path)
    assert models == {"org/test": row}
    data["rows"][0]["subsetScores"][subset][split] = 0.9
    atomic_json(path, data)
    with pytest.raises(ValueError, match="snapshots disagree"):
        panel._load_panel(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        panel._by_model([row, row])


def test_predictions_require_original_official_rows_and_valid_hashes(tmp_path):
    base = tmp_path / "bm25_second"
    base.mkdir()
    result = {"freeze": "test", "query_files": {}, "tasks": {}}
    for task in panel.TASKS:
        rows = [{"qid": "1", "population": "original", "form": {"official": 0.25}, "lemma": {"official": 1}},
                {"qid": "2", "population": "original", "form": {"official": 0.75}, "lemma": {"official": 0.75}},
                {"qid": "1", "population": "external", "form": {"official": 0}, "lemma": {"official": 0}}]
        path = base / (task + ".jsonl.gz")
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        result["tasks"][task] = {"original": {"queries": 2, "official_form": 0.5, "official_lemma": 0.875}}
        result["query_files"][path.name] = digest_file(path)
    receipt = _hash(result)
    release = base / "releases" / receipt
    release.mkdir(parents=True)
    for src in base.glob("*.gz"):
        src.rename(release / src.name)
    atomic_json(release / "results.json", result)
    atomic_json(base / "active.json", {"freeze": "test", "release": receipt,
                                      "results_sha256": digest_file(release / "results.json")})
    _, predictions = panel._original_predictions(tmp_path)
    assert all(v["p0"] == 0.5 and v["p1"] == 0.6875 for v in predictions.values())
    (release / path.name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="questions changed"):
        panel._original_predictions(tmp_path)
