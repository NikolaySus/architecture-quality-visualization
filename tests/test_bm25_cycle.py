from dataclasses import replace
from itertools import combinations

import pytest

from research.language_resources.storage import atomic_json, read_json
from research.rumteb_benchmark_selection.bm25_cycle import _seal, summarize, task_digest
from research.rumteb_benchmark_selection.bm25_groups import _similar_pairs, independent_groups
from research.rumteb_benchmark_selection.task_data import Query, Task


def query(qid, text, group):
    return Query(qid, text, (0, 1), (), {0: 1}, "external", group)


def task(name, qs):
    return Task(name, "reranking", "ndcg_at_10", "v1", ("a", "b"), ("документ", "статья"), tuple(qs), {})


def test_no_old_group_can_enter_through_a_new_alias_or_other_task():
    old = {
        "RuBQRetrieval": task(
            "RuBQRetrieval",
            [
                query("0", "В каком году родился писатель?", "old"),
                query("1", "Далеко ли до Южного полюса?", "old2"),
            ],
        )
    }
    new = {
        "RuBQReranking": task(
            "RuBQReranking",
            [
                query("a", "Писатель родился в каком году", "rubq.uid/2"),
                query("b", "Что произойдёт с этим предметом?", "rubq.uid/3"),
                query("c", "Совершенно новое событие?", "rubq.uid/7"),
            ],
        ),
        "MIRACLReranking": task(
            "MIRACLReranking",
            [
                query("d", "что произойдет с этим предметом!", "miracl.ru.native/9"),
                query("e", "Кто исполнил главную роль?", "miracl.ru.native/8"),
                query("f", "совершенно НОВОЕ событие", "miracl.ru.native/7"),
            ],
        ),
    }
    native = [{"question_text": "Далеко ли до Южного полюса?", "uid": 3}]
    clean, audit = independent_groups(old, new, rubq_test=native)
    assert [q.qid for q in clean["MIRACLReranking"].queries] == ["e", "f"]
    assert [r["qid"] for r in audit["RuBQReranking"]["excluded"]] == ["a", "b"]
    assert clean["RuBQReranking"].queries[0].group == clean["MIRACLReranking"].queries[1].group
    assert task_digest(clean["RuBQReranking"]) != task_digest(new["RuBQReranking"])
    q = clean["RuBQReranking"].queries[0]
    changed = replace(clean["RuBQReranking"], queries=(replace(q, outside_gold={"x": 1}),))
    assert task_digest(changed) != task_digest(clean["RuBQReranking"])


def test_trigram_prefix_filter_matches_exact_jaccard():
    texts = sorted(
        {
            "в каком году родилась знаменитая актриса мария степанова" + s
            for s in ("", "а", " из москвы", " из томска", " и почему")
        }
        | {"другой вопрос"}
    )
    grams = {t: {(" " + t + " ")[i : i + 3] for i in range(len(t))} for t in texts}
    want = {
        frozenset((a, b))
        for a, b in combinations(texts, 2)
        if 5 * len(grams[a] & grams[b]) >= 4 * len(grams[a] | grams[b])
    }
    assert want
    assert {frozenset(pair) for pair in _similar_pairs(texts)} == want


def test_full_population_includes_unreachable_queries_and_refuses_reopening(tmp_path):
    settings = {"tasks": list("abcd"), "min_control_groups": 30, "family_alpha": 0.05}
    rows = [
        {
            "qid": str(i),
            "group": "one",
            "pool_size": 10,
            "nrel": i,
            "nrel_outside": 1 - i,
            "form": {"neutral": 0.0, "official": 0.0},
            "lemma": {"neutral": float(i), "official": float(i)},
        }
        for i in range(2)
    ]
    out = summarize(rows, settings, is_external=True)
    assert out["lemma"] == 0.5 and out["status"] == "inconclusive"
    assert out["zero_reachable"] == 1 and out["diagnostics"]["reachable"]["lemma"] == 1.0
    first = _seal(tmp_path, settings)
    atomic_json(tmp_path / "opened.json", {"freeze": first})
    assert _seal(tmp_path, settings) == first
    with pytest.raises(ValueError, match="already opened"):
        _seal(tmp_path, dict(settings, family_alpha=0.99))
    assert read_json(tmp_path / "frozen.json") == {"freeze": first}
