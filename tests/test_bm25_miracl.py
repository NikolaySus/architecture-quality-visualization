import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from research.rumteb_benchmark_selection import bm25_miracl as mir
from research.rumteb_benchmark_selection.task_data import Task


def _fixture(tmp_path, corrupt=False):
    topics, old, qrels = [tmp_path / f"{name}.tsv" for name in ("topics", "old", "qrels")]
    topics.write_text("11\tНовый вопрос?\n12\tЕщё вопрос?\n", encoding="utf-8")
    old.write_text("51\tРанний вопрос?\n", encoding="utf-8")
    qrels.write_text("11\tQ0\t7#1\t1\n11\tQ0\t6#0\t0\n12\tQ0\t6#0\t1\n", encoding="utf-8")
    missing = {"docid": "7#1", "title": "Снаружи", "text": "Текст"}
    inside = {"docid": "6#0", "title": "Заглавие", "text": "Абзац"}
    records = [
        {"query_id": "11", "query": "Новый вопрос?", "positive_passages": [missing],
         "negative_passages": [] if corrupt else [inside]},
        {"query_id": "12", "query": "Ещё вопрос?", "positive_passages": [inside], "negative_passages": []},
    ]
    passages = tmp_path / "passages.parquet"
    pq.write_table(pa.Table.from_pylist(records), passages)
    old_qrels = tmp_path / "old-qrels.tsv"
    old_qrels.write_text("51\tQ0\t6#0\t1\n", encoding="utf-8")
    old_passages = tmp_path / "old.parquet"
    pq.write_table(pa.Table.from_pylist([{"query_id": "51", "query": "Ранний вопрос?",
                                         "positive_passages": [inside], "negative_passages": []}]), old_passages)
    return {"topics": topics, "old_topics": old, "judgments": qrels, "passages": passages,
            "old_judgments": old_qrels, "old_passages": old_passages}


def _task(name, kind):
    return Task(name, kind, "ndcg_at_10", "fixture", ("6#0",), ("Заглавие Абзац",), (), {})


def test_external_judged_lists_and_unreachable_gold(monkeypatch, tmp_path):
    files = _fixture(tmp_path)
    monkeypatch.setattr(mir, "_acquire", lambda _: files)
    old = _task("search", "retrieval")
    tasks, receipt = mir.external(tmp_path, old, _task("rerank", "reranking"), pool_method="judged_only")
    search, rerank = tasks["search"], tasks["rerank"]
    assert search.doc_ids is old.doc_ids and search.doc_texts is old.doc_texts
    assert [(q.qid, q.candidates, q.outside_gold) for q in search.queries] == [
        ("11", None, {"7#1": 1}), ("12", None, {})
    ]
    assert search.queries[0].gold == {0: 0}
    assert [q.group for q in rerank.queries] == [search.queries[0].group]
    assert [len(q.candidates) for q in rerank.queries] == [2]
    assert all(q.split == "external" and not q.outside_gold for q in rerank.queries)
    assert set(rerank.doc_ids) == {"11/7#1", "11/6#0"}
    assert receipt["reranking"]["excluded_without_native_positive_and_negative"] == 1
    assert receipt["reranking"]["mixed_lists"] == 1
    assert receipt["retrieval"]["outside_positives"] == 1
    assert receipt["pool_fidelity"] == "alternative_judged_lists"


def test_native_mirror_must_cover_exactly_the_official_qrels(tmp_path):
    with pytest.raises(ValueError, match="qrels"):
        mir._read(_fixture(tmp_path, corrupt=True))
    files = _fixture(tmp_path)
    files["old_topics"].write_text("11\tНовый вопрос?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="native IDs overlap"):
        mir._read(files)


def test_external_native_pool_can_have_no_relevant_or_judged_documents():
    questions = {"q": "Текст?"}
    texts = {"x": "Положительный"}
    task = mir._reranking(_task("rerank", "reranking"), questions, {"q": {"x": 1, "d": 0}}, texts,
                          [("q", [("new", "Новый абзац"), ("d", "Старый")])], "public-bm25")
    q = task.queries[0]
    assert len(q.candidates) == 2 and list(q.gold.values()) == [0, 0] and not q.outside_gold
    with pytest.raises(ValueError, match="Duplicate candidate"):
        mir._reranking(task, questions, {"q": {}}, texts, [("q", [("x", "а"), ("x", "а")])], "public-bm25")
    repeated = mir._reranking(task, questions, {"q": {"x": 1}}, texts,
                              [("q", [("different-id", "Положительный")])], "public-bm25")
    assert repeated.queries[0].gold == {0: 1}
    empty = mir._reranking(task, questions, {"q": {"x": 1}}, texts, [("q", [])], "public-bm25")
    assert empty.queries[0].candidates == () and not empty.queries[0].gold
