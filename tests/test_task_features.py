from dataclasses import replace

import numpy as np
import pytest

from research.rumteb_benchmark_selection.task_data import Task, Query
from research.rumteb_benchmark_selection.task_features import build_features, feature_directory, iter_geometry, load_feature_rows
from research.rumteb_benchmark_selection.task_index import Index
from research.rumteb_benchmark_selection.task_lexicon import Language


def fixture():
    lang = Language({"кошка":"кошка", "кошки":"кошка", "кот":"кот", "ёж":"ёж", "еж":"еж", "спит":"спать"},
                    {"кот":3., "кошка":4., "спать":1.}, {"кошка":30, "кот":20, "спать":50},
                    {"кошка":("l1","s1","S"), "кот":("l2","s2","S")}, {"graph":"fixture"})
    docs = ("кошка", "кот", "спит", "Ёж", "еж", "неизвестно")
    queries = (Query("q0","кошки",None,(),{0:1,1:0},"dev","x"),
               Query("q1","кошка",None,(),{2:0},"control","y"))
    return Task("tiny","retrieval","ndcg_at_10","r",tuple("abcdef"),docs,queries,{}),lang


def test_full_sparse_retrieval_and_masking():
    task, lang = fixture()
    index = Index(task.doc_texts, lang)
    scored = index.score("Кошки")
    assert scored.scores["binary_form"].sum() == 0
    assert scored.scores["binary_lemma"][0] == 1
    assert scored.scores["tfidf"][1] == 0
    assert 0 < scored.scores["synset"][1] < scored.scores["synset_strong"][1] < 1
    assert sum(scored.scores["synset"] > 0) == 2
    reranked = index.score("кошки", (2,1,0,3), (0,))
    for method in scored.scores:
        np.testing.assert_allclose(reranked.scores[method], scored.scores[method][[2,1,3]])
    assert index.score("ёж").scores["binary_lemma"][4] == 0
    assert index.score("неизвестно").lemma_coverage == 0


def test_positive_and_unjudged_contrasts_do_not_feed_back_into_scores(tmp_path):
    task, lang = fixture()
    first = build_features(task, tmp_path, language=lang)
    rows = load_feature_rows(task, tmp_path)
    assert {d["qid"] for d in rows} == {"q0","q1"}
    assert rows[0]["contrasts"]["tfidf"]["published_zero"]["pairs"] == 1
    assert rows[0]["contrasts"]["tfidf"]["unjudged"]["pairs"] == 4
    assert rows[1]["features"]["lexical_margin"] is None
    assert rows[1]["metrics"]["tfidf"]["neutral"] == 0
    [(qid, docs, matrix)] = list(iter_geometry(task, tmp_path, {"q0"}))
    assert qid == "q0" and len(docs) == 6
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-7)
    np.testing.assert_allclose(np.diag(matrix), 1., atol=1e-6)
    assert first == build_features(task, tmp_path, language=lang)
    # Change every document ID, order and gold labels. Candidate lists are also permuted.
    order = [3,5,4,2,1,0]
    q = replace(task.queries[0], candidates=(3,1,0,4,2,5), gold={0:1,1:1})
    moved = replace(task, doc_ids=tuple("zyxwvu"), doc_texts=tuple(task.doc_texts[i] for i in order), queries=(q,))
    build_features(moved, tmp_path, language=lang)
    row = load_feature_rows(moved, tmp_path)[0]
    assert row["blind_score_sha256"] == rows[0]["blind_score_sha256"]
    assert row["metrics"]["synset"]["neutral"] != rows[0]["metrics"]["synset"]["neutral"]
    p = feature_directory(moved, tmp_path)/"queries.jsonl.gz"
    p.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Corrupted"):
        load_feature_rows(moved, tmp_path)


def test_shortlist_resolves_ties_using_text():
    task, lang = fixture()
    direct = Index(task.doc_texts, lang)
    reverse = Index(task.doc_texts[::-1], lang)
    a = direct.score("пусто")
    b = reverse.score("пусто")
    ix, iy = direct.shortlist(a,3), reverse.shortlist(b,3)
    assert [task.doc_texts[i] for i in ix] == [task.doc_texts[::-1][i] for i in iy]


def test_sparse_frequency_reproduces_published_pairwise_formula():
    from collections import Counter
    from research.language_resources.enrichment_frequency import _bag_scores, _weight
    from research.rumteb_benchmark_selection.task_index import canonical_lemma, tokens

    _, language = fixture()
    docs = ("Кот спит", "кошки спят", "кот кот", "ёж", "неизвестный кот")
    query = "Кот спит"
    index = Index(docs, language)
    scored = index.score(query)
    def bag(t):
        return Counter(canonical_lemma(word, language) for word in tokens(t))
    prior = {w:(n, language.idf[w]) for w, n in language.support.items()}
    for i, text in enumerate(docs):
        q, d = bag(query), bag(text)
        binary, tfidf, _ = _bag_scores(q, [d], prior, avgdl=index.avgdl)
        support = max((language.support.get(k,0) for k in q.keys() & d.keys()), default=0)
        assert scored.scores["tfidf"][i] == pytest.approx(binary[0] + _weight(support)*(tfidf[0]-binary[0]))


def test_development_bm25_changes_only_requested_weight():
    from research.rumteb_benchmark_selection.task_development import _bm25
    task, lang = fixture()
    index = Index(task.doc_texts, lang)
    docs = np.array([1,0,3])
    base, same = _bm25({"кот":1}, index.lemmas, docs, index.lemmas.bm_idf)
    assert np.array_equal(base,same)
    np.testing.assert_allclose(base,index.score("кот", docs).scores["bm25"])
    _, altered = _bm25({"кот":1}, index.lemmas, docs, 2*index.lemmas.bm_idf)
    np.testing.assert_allclose(altered,2*base)


def test_external_inputs_reject_new_tokenizer_or_damaged_coordinate(tmp_path, monkeypatch):
    import re
    from types import SimpleNamespace
    from research.language_resources.storage import atomic_json, digest_file
    from research.rumteb_benchmark_selection import task_inputs

    ws = SimpleNamespace(root=tmp_path, generation=lambda: {"id":"fixture"})
    base = tmp_path/"tensor"/"fixture"
    base.mkdir(parents=True)
    files = {}
    for name in task_inputs.COORDINATES:
        p = base/name
        p.write_bytes(name.encode())
        files[name] = {"bytes":p.stat().st_size,"sha256":digest_file(p)}
    manifest = base/"manifest.json"
    atomic_json(manifest, {"generation":{"id":"fixture"}, "files":files})
    monkeypatch.setattr(task_inputs, "TOPOLOGY_SHA256", digest_file(manifest))
    monkeypatch.setattr(task_inputs, "EXPECTED_UNICODE", task_inputs.unicodedata.unidata_version)
    verified = task_inputs.verify_inputs(ws)
    assert set(verified["topology_coordinates_sha256"]) == set(files)
    data = base/task_inputs.COORDINATES[0]
    data.write_bytes(b"x"*data.stat().st_size)
    with pytest.raises(ValueError, match="Corrupt topology"):
        task_inputs.verify_inputs(ws)
    monkeypatch.setattr(task_inputs.task_index, "WORD_PATTERN", re.compile("x"))
    with pytest.raises(ValueError, match="Tokenizer"):
        task_inputs.verify_inputs(ws)
