from dataclasses import replace
import json

import numpy as np
import pytest

from research.rumteb_benchmark_selection import task_models as external
from research.rumteb_benchmark_selection.task_data import Query, Task


def _sample():
    questions = (Query("sample", "запрос", (2, 1, 0), (), {2: 1, 1: 0, 0: 0}, "dev", "group"),)
    return Task(
        "example",
        "reranking",
        "map_at_1000",
        "frozen",
        ("negative-B", "negative-A", "apositive-C"),
        ("текст", "текст", "текст"),
        questions,
        {},
    )


def test_external_catalog_never_exposes_labels_or_role_ids(tmp_path):
    task = _sample()
    root, files = external._catalog({task.name: task}, tmp_path)
    assert {
        tuple(json.loads(row)) for row in (root / "catalog.jsonl").read_text(encoding="utf8").splitlines()
    } == {("query", "запрос"), ("passage", "текст")}
    alternate = replace(
        task, doc_ids=("x", "y", "z"), queries=(replace(task.queries[0], gold={0: 1}, qid="x"),)
    )
    assert external._catalog({task.name: alternate}, tmp_path)[0] == root
    with np.load(files[task.name]) as axes:
        assert len(set(axes["documents"])) == 1
        assert axes["queries"][0] != axes["documents"][0]


def test_external_tied_and_excluded_scores_are_gold_independent(tmp_path):
    task = _sample()
    root, axes = external._catalog({task.name: task}, tmp_path)
    model_dir = root / "test"
    model_dir.mkdir()
    np.save(model_dir / "vectors.npy", np.ones((2, 3), dtype="f") / np.float32(np.sqrt(3)))
    (model_dir / "progress.json").write_text('{"sha256":"fixture"}')

    def run(value):
        result = external._read(external._score(value, model_dir, axes[task.name]))
        return result["rows"]["sample"]

    first = run(task)
    assert first["neutral"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    alternate = replace(task, queries=(replace(task.queries[0], gold={1: 1}),))
    assert run(alternate)["score_sha256"] == first["score_sha256"]
    excluded = replace(task, queries=(replace(task.queries[0], excluded=(1,)),))
    assert run(excluded)["neutral"] == pytest.approx(0.75)
    retrieval = replace(
        task, kind="retrieval", queries=(replace(task.queries[0], candidates=None, excluded=(1,)),)
    )
    assert run(retrieval) == run(excluded)


def test_external_axes_preserve_earlier_coordinate_generation(tmp_path):
    original = replace(_sample(), doc_texts=("первый", "второй", "третий"))
    root, axes = external._catalog({original.name: original}, tmp_path)
    index = axes[original.name]
    saved = index.read_bytes()
    other = replace(original, doc_texts=original.doc_texts[::-1])
    shared, reordered = external._catalog({other.name: other}, tmp_path)
    assert shared == root and reordered[other.name] != index
    assert saved == index.read_bytes()
    with np.load(reordered[other.name]) as after, np.load(index) as before:
        assert np.array_equal(after["documents"], before["documents"][::-1])


def test_encoder_recipe_and_blocks_are_stable():
    recipes = {s["model"]: external._prefixes(s) for s in external.probes.MODELS}
    assert recipes["intfloat/multilingual-e5-small"] == {"query": "query: ", "passage": "passage: "}
    assert recipes["cointegrated/rubert-tiny2"] == {"query": "", "passage": ""}
    docs = np.asarray([[1.0, 2.0], [3.0, 5.0], [-1.0, 8.0]], dtype="f")
    q = np.array([0.1, 0.3], dtype="f")
    assert np.array_equal(external._cosines(q, docs)[::-1], external._cosines(q, docs[::-1]))


def test_validation_reader_checks_all_three_artifacts_before_use(tmp_path):
    base = tmp_path / "model_validation"
    base.mkdir()
    entries = {}
    for index, model in enumerate(external.MODEL_IDS):
        path = base / f"{index}.json"
        external._json(path, {"rows": {"question": {"neutral": 0.25, "official": 1.0}}})
        entries[model] = {"path": path.name, "sha256": external._sha(path)}
    external._json(base / "active.json", {"tasks": {"fixture": entries}})
    assert external.load_model_rows("fixture", tmp_path) == {
        model: {"question": 0.25} for model in external.MODEL_IDS
    }
    (base / "1.json").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Damaged"):
        external.load_model_rows("fixture", tmp_path)
