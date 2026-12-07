from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from research.rumteb_benchmark_selection.task_audit import chance, debiased_cka
from research.rumteb_benchmark_selection.task_metrics import ranking_metrics, score_query
from research.rumteb_benchmark_selection.task_validation import (
    choose_on_development,
    ridge_predict,
    validate,
)


@pytest.mark.parametrize("metric", ["ndcg_at_10", "map_at_1000"])
def test_ties_match_exact_permutation_expectation(metric):
    grades = np.array([1, 0, 1, 0, 0, 1])
    scores = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    expected = []
    for top in permutations(range(3)):
        for low in permutations(range(3, 6)):
            order = grades[list(top + low)]
            ranks = np.flatnonzero(order) + 1
            if metric == "ndcg_at_10":
                expected.append(
                    (1 / np.log2(1 + ranks)).sum() / (1 / np.log2(1 + np.arange(1, 4))).sum()
                )
            else:
                expected.append(np.mean(np.arange(1, 4) / ranks))
    ids = np.array(["a", "b", "c", "d", "e", "f"])
    normal = ranking_metrics(scores, grades, metric=metric, ids=ids)
    assert normal["neutral"] == pytest.approx(np.mean(expected))
    p = np.array([3, 5, 1, 4, 0, 2])
    assert ranking_metrics(scores[p], grades[p], metric=metric, ids=ids[p]) == pytest.approx(normal)
    assert ranking_metrics(scores, grades, metric=metric, ids=ids[::-1])["neutral"] == normal["neutral"]
    assert score_query(scores, [], metric)["neutral"] == 0
    assert chance(6, 3, metric) == pytest.approx(
        ranking_metrics(scores * 0, grades, metric=metric)["neutral"]
    )


def test_ndcg_cut_tie_including_many_zeros_and_deep_ap():
    assert score_query(np.arange(1002), [0], "map_at_1000")["neutral"] == 0.0
    assert score_query(np.zeros(20), [0], "ndcg_at_10")["neutral"] == pytest.approx(
        sum(1 / np.log2(j + 1) for j in range(1, 11)) / 20
    )


def test_development_regression_does_not_fit_test_labels():
    x = np.arange(100, dtype=float).reshape(50, 2)
    x[15, 1] = np.nan
    dev = np.arange(50) < 28
    y = np.linspace(0, 1, 50)
    initial = ridge_predict(x, y, dev)
    y[~dev] = 0.0
    assert np.array_equal(initial, ridge_predict(x, y, dev))


def test_one_benchmark_can_veto_promotion():
    p = {
        "tasks": ["a", "b", "c", "d"],
        "models": ["x", "y", "z"],
        "rank": {"r": {"variants": ["new"], "comparators": ["bm25"]}},
        "difficulty": {"d": ["f"]},
        "family_alpha": 0.05,
        "min_control_groups": 5,
    }
    rows, refs, tasks = {}, {}, {}
    for name in p["tasks"]:
        rs = [
            {
                "qid": str(i),
                "group": str(i),
                "split": "dev" if i < 20 else "control",
                "qlen": 3,
                "nrel": 1,
                "pool_size": 20,
                "doclen_mean": 12,
                "features": {"f": i % 2},
                "metrics": {
                    k: {"neutral": v, "official": v}
                    for k, v in (("new", float(name != "d")), ("bm25", 0.5))
                },
            }
            for i in range(50)
        ]
        rows[name] = rs
        refs[name] = {m: {r["qid"]: int(r["qid"]) % 2 for r in rs} for m in p["models"]}
        tasks[name] = SimpleNamespace(queries=[SimpleNamespace(**r) for r in rs])
    selected = choose_on_development({n: r[:20] for n, r in rows.items()}, p)
    with pytest.raises(ValueError, match="development"):
        choose_on_development(rows, p)
    out = validate(tasks, rows, refs, selected, p)
    assert out["decisions"] == {"r": "rejected", "d": "accepted"}
    assert out["primary_comparisons"] == 8
    assert out["tasks"]["a"]["rank"]["r"]["comparisons"]["bm25"]["effect"]["lo"] > 0


def test_cka_rotation_invariance_and_undefined_shapes():
    v = np.random.default_rng(5).normal(size=(12, 6))
    rot, _ = np.linalg.qr(v[:6])
    assert debiased_cka(v @ v.T, (v @ rot) @ (v @ rot).T) == pytest.approx(1.0)
    assert debiased_cka(np.ones((4, 4)), np.eye(4)) is None


def test_sealed_publication_and_replay(tmp_path, monkeypatch):
    import gzip
    import json
    from research.language_resources.storage import atomic_json, digest_file, read_json
    from research.rumteb_benchmark_selection import task_audit, task_cycle as cycle
    from research.rumteb_benchmark_selection import task_features as features, task_models as models
    from research.rumteb_benchmark_selection.task_data import Task, Query

    p = {
        "version": "test",
        "tasks": ["test"],
        "models": ["m"],
        "rank": {"r": {"variants": ["new"], "comparators": ["bm25"]}},
        "difficulty": {},
        "family_alpha": 0.05,
        "min_control_groups": 2,
    }
    qs = tuple(
        Query(str(i), "x", (0, 1), (), {0: 1}, "dev" if i < 3 else "control", str(i)) for i in range(8)
    )
    task = Task("test", "reranking", "ndcg_at_10", "r", ("A", "B"), ("a", "b"), qs, {})
    rows = [
        {
            "qid": q.qid,
            "group": q.group,
            "split": q.split,
            "qlen": 1,
            "pool_size": 2,
            "nrel": 1,
            "doclen_mean": 1.0,
            "coverage": {"explicit_zero": 0, "unjudged": 1},
            "features": {},
            "metrics": {
                k: {"official": v, "neutral": v}
                for k, v in (("new", 1.0), ("bm25", 0.6), ("binary_form", 0.6))
            },
        }
        for q in qs
    ]
    package = tmp_path / "features" / "test" / "digest"
    package.mkdir(parents=True)
    path = package / "local-scores.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for q in qs:
            print(
                json.dumps(
                    {
                        "qid": q.qid,
                        "doc_rows": [1, 0],
                        "scores": {
                            "bm25": [0.0, 0.2],
                            "binary_form": [0.0, 0.3],
                            "new": [0.0, 0.4],
                            "other": [1.0, 0.0],
                        },
                    }
                ),
                file=f,
            )
    manifest = {"signature": "digest", "files": {path.name: digest_file(path)}}
    monkeypatch.setattr(cycle, "protocol", lambda: p)
    monkeypatch.setattr(cycle, "_language", lambda _: {"language": "test"})
    atomic_json(tmp_path / "prepared" / "active.json", {"release": "test"})
    monkeypatch.setattr(cycle, "prepare", lambda w: None)
    monkeypatch.setattr(cycle.task_data, "load_task", lambda w, n: task)
    monkeypatch.setattr(cycle.task_data, "load_tasks", lambda w: {"test": task})
    monkeypatch.setattr(features, "load_feature_rows", lambda t, w: rows)
    monkeypatch.setattr(features, "build_features", lambda t, w: manifest)
    monkeypatch.setattr(features, "feature_manifest", lambda t, w: manifest)
    monkeypatch.setattr(task_audit, "benchmark_audit", lambda ts, w: {})
    monkeypatch.setattr(task_audit, "geometry_audit", lambda ts, w, m: {})
    monkeypatch.setattr(models, "evaluate_models", lambda ts, w: {"control": "one"})
    monkeypatch.setattr(models, "load_model_rows", lambda t, w: {"m": {q.qid: 0.7 for q in qs}})
    cycle.build(tmp_path)
    published = cycle.evaluate(tmp_path)
    assert published["decisions"] == {"r": "accepted"}
    assert cycle.build(tmp_path)["freeze"] == published["freeze"]
    assert cycle.evaluate(tmp_path) == published
    _, query = cycle.load_representation("test", tmp_path)
    assert query["0"]["ideal_metric"] == 1 and query["0"]["unjudged"] == 1
    assert dict(cycle.iter_candidate_pool("test", "0", tmp_path))["A"] == {
        "bm25": 0.2,
        "binary_form": 0.3,
        "new": 0.4,
    }
    before = read_json(tmp_path / "representations" / "active.json")
    monkeypatch.setattr(models, "evaluate_models", lambda ts, w: {"control": "changed"})
    with pytest.raises(ValueError, match="already opened"):
        cycle.evaluate(tmp_path)
    p["version"] = "changed"
    with pytest.raises(ValueError, match="already been opened"):
        cycle.build(tmp_path)
    assert read_json(tmp_path / "representations" / "active.json") == before
