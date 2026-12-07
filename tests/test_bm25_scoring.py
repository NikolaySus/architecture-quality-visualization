from dataclasses import replace

import numpy as np
import pytest

from research.rumteb_benchmark_selection import bm25_scoring as bm
from research.rumteb_benchmark_selection.task_data import Query, Task
from research.rumteb_benchmark_selection.task_development import _bm25
from research.rumteb_benchmark_selection.task_features import build_features, feature_directory
from research.rumteb_benchmark_selection.task_index import Index
from research.rumteb_benchmark_selection.task_lexicon import Language
from research.rumteb_benchmark_selection.task_metrics import score_query


def fixture(kind="retrieval", metric="ndcg_at_10"):
    mapping = {"кот": "кот", "кота": "кот", "коты": "кот"}
    lang = Language(mapping, {}, {}, {}, {"lexical_sha256": "unit"})
    docs = ("кот рычит", "коты кота кот", "ёж", "еж", "коты", "другой")
    candidates = (3, 0, 1, 2, 4, 5) if kind == "reranking" else None
    query = Query("id", "Кот кота приятель", candidates, (), {1: 1}, "external", "family/id")
    task = Task("test", kind, metric, "revision", tuple("ABCDEF"), docs, (query,), {})
    return task, lang


def scorer(task, lang):
    index = Index(task.doc_texts, lang)
    return bm.Scorer(task, index.forms, index.lemmas, lang.forms, "pkg")


@pytest.mark.parametrize("kind,metric", [("retrieval", "ndcg_at_10"), ("reranking", "map_at_1000")])
def test_frozen_scores_match_first_cycle_including_merged_query_terms(kind, metric):
    task, lang = fixture(kind, metric)
    index = Index(task.doc_texts, lang)
    state = scorer(task, lang)
    q = task.queries[0]
    candidate_rows = np.asarray(q.candidates) if q.candidates is not None else np.arange(len(task.doc_ids))
    form = index.score(q.text, q.candidates).scores["bm25"]
    expected, _ = _bm25({"кот", "?приятель"}, index.lemmas, candidate_rows, index.lemmas.bm_idf)
    penalty = 1.2 * (0.25 + 0.75 * index.forms.length / index.avgdl)
    np.testing.assert_allclose(
        bm._score_terms(["кот", "?приятель"], state.lemma, state.lemma.bm_idf, penalty,
                        candidate_rows), expected, rtol=1e-14)
    row, = bm.score_task(state, task)
    positive_positions = np.flatnonzero(candidate_rows == 1)
    ids = np.asarray(task.doc_ids)[candidate_rows]
    assert row["form"] == score_query(form, positive_positions, metric, ids)
    assert row["lemma"] == score_query(expected, positive_positions, metric, ids)
    assert row["nrel_total"] == row["nrel"] == 1 and row["pool_size"] == len(task.doc_ids)


def test_new_documents_keep_df_avgdl_and_literal_oov_namespaces():
    original, lang = fixture("reranking", "map_at_1000")
    state = scorer(original, lang)
    docs = ("ёжи", "ёжи", "коты коты коты", "кота ёжи", "коты", "длинный " * 50)
    q = Query("new", "кот ёжи", (0, 1, 2, 3, 4), (), {3: 1}, "external", "new")
    task = replace(original, doc_ids=tuple("uvwxyz"), doc_texts=docs, queries=(q,))
    forms, lemmas, local = bm._external_bags(task, lang.forms)
    assert "?ёжи" in lemmas.vocabulary and "ёжи" not in lemmas.vocabulary
    assert len(local) == 5
    external_idf = bm._idf(lemmas, state.lemma)
    unseen = np.log1p((6 + .5) / .5)
    assert external_idf[lemmas.vocabulary["?ёжи"]] == unseen
    known = state.lemma.bm_idf[state.lemma.vocabulary["кот"]]
    assert external_idf[lemmas.vocabulary["кот"]] == known
    avgdl = sum(len(doc.split()) for doc in original.doc_texts) / len(original.doc_texts)
    k = lambda n: 1.2 * (.25 + .75 * n / avgdl)
    expected = np.array([unseen * 2.2 / (1 + k(1)), unseen * 2.2 / (1 + k(1)),
                         known * 6.6 / (3 + k(3)), (unseen + known) * 2.2 / (1 + k(2)),
                         known * 2.2 / (1 + k(1))])
    penalty = 1.2 * (.25 + .75 * forms.length / avgdl)
    scores = bm._score_terms(["кот", "?ёжи"], lemmas, external_idf, penalty,
                             np.array([local[i] for i in q.candidates]))
    np.testing.assert_allclose(scores, expected, rtol=1e-14)
    result, = bm.score_task(state, task)
    assert result["lemma"] == score_query(expected, [3], task.metric, ids=np.array(list("uvwxy")))
    # Identical texts share document TF storage but remain separate ranked occurrences.
    assert local[0] == local[1] and len(forms.length) == 4
    twins = replace(q, text="ёжи", candidates=(0, 1), gold={0: 1, 1: 0})
    tied, = bm.score_task(state, replace(task, queries=(twins,)))
    assert tied["pool_size"] == 2 and tied["nrel"] == 1
    assert tied["lemma"] == {"neutral": .75, "official": .5}


def test_unchanged_terms_preserve_ties_bit_for_bit(monkeypatch):
    task, _ = fixture()
    # df(x)=2, tf=3 versus tf=9. In float64 the position of the multiplication
    # by IDF can make formerly tied scores different on these exact lengths.
    docs = ("x x x", " ".join(["x"]*9+["y", "z"]), "b", "c", "e", "g h", "i j")
    identity = Language({"x":"x"}, {}, {}, {}, {})
    q = replace(task.queries[0], text="x", gold={0:1, 1:0})
    task = replace(task, doc_ids=tuple("ABCDEFG"), doc_texts=docs, queries=(q,))
    row, = bm.score_task(scorer(task, identity), task)
    assert row["form"] == row["lemma"]

    # A bijective renaming and unknown-word prefixes must also preserve the
    # order of summands. Capture the actual arrays fed into both metric calls.
    renamed = Language({"x":"а", "y":"б"}, {}, {}, {}, {})
    original_metric = bm.score_query
    observed = []
    def capture(scores, *args, **kwargs):
        observed.append(scores.copy())
        return original_metric(scores, *args, **kwargs)
    monkeypatch.setattr(bm, "score_query", capture)
    q = replace(q, text="z y x z")
    bm.score_task(scorer(task, renamed), replace(task, queries=(q,)))
    np.testing.assert_array_equal(*observed)


def test_ties_exclusions_and_unreachable_positive_in_denominator():
    task, lang = fixture()
    state = scorer(task, lang)
    q = replace(task.queries[0], text="невстречавшееся", excluded=(5,),
                gold={0: 1, 5: 0}, outside_gold={"absent": 1})
    row, = bm.score_task(state, replace(task, queries=(q,)))
    expected = score_query(np.zeros(5), [0], task.metric, ids=np.arange(5))
    divisor = 1 + 1 / np.log2(3)
    assert row["pool_size"] == 5 and row["nrel_outside"] == 1 and row["nrel_total"] == 2
    for mode in expected:
        assert row["lemma"][mode] == pytest.approx(expected[mode] / divisor)
    assert row["lemma"] == row["form"]
    with pytest.raises(ValueError, match="full original corpus"):
        bm.score_task(state, replace(task, doc_texts=task.doc_texts[:-1], doc_ids=task.doc_ids[:-1]))


def test_verified_sparse_cache_loading_and_corruption(tmp_path, monkeypatch):
    task, lang = fixture()
    build_features(task, tmp_path, language=lang)
    monkeypatch.setattr(bm, "_clean_lemmas", lambda checksum: lang.forms if checksum == "unit" else {})
    loaded = bm.build_scorer(task, tmp_path)
    assert bm.score_task(loaded, task) == bm.score_task(scorer(task, lang), task)
    with pytest.raises(ValueError, match="supplied original"):
        bm.build_scorer(replace(task, doc_texts=task.doc_texts[::-1]), tmp_path)
    (feature_directory(task, tmp_path) / "document-bags.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Corrupt"):
        bm.build_scorer(task, tmp_path)
