from dataclasses import replace

import pytest

from research.rumteb_benchmark_selection.bm25_rubq import _adapt, _verify_reference
from research.rumteb_benchmark_selection.task_data import Query, Task


def _row(uid, positive, pool):
    return {"uid": uid, "question_text": f"Вопрос {uid}?",
            "paragraphs_uids": {"all_related": pool, "with_answer": positive}}


def _task(name, kind, passages):
    return Task(name, kind, "ndcg_at_10", "reference", tuple(passages), tuple(passages.values()), (),
                {"ignore_identical_ids": kind == "retrieval"})


def test_external_rubq_preserves_masks_unreachable_positive_and_repeated_passages():
    passages = {str(i): f"текст {i}" for i in range(11)}
    retrieval = _task("ret", "retrieval", dict(list(passages.items())[:10]))
    reranking = _task("rer", "reranking", {})
    questions = [_row(0, [0], list(range(11))), _row(1, [10], list(range(11))),
                 _row(2, [5], [5, 6]), _row(3, [], [1, 2])]
    tasks, info = _adapt(questions, passages, retrieval, reranking)
    ret, rer = tasks["ret"], tasks["rer"]
    assert ret.doc_ids is retrieval.doc_ids and ret.doc_texts is retrieval.doc_texts
    assert len(ret.queries) == 3 and len(rer.queries) == 2
    a, b, _ = ret.queries
    assert a.excluded == () and a.gold == {0: 1} and a.group == "rubq.uid/0" and a.split == "external"
    assert b.outside_gold == {"10": 1} and b.gold == {} and info["retrieval_positive_judgments_outside"] == {"1": ["10"]}
    assert len(rer.doc_ids) == len(set(rer.doc_ids)) == len(rer.doc_texts) == 22
    assert rer.doc_texts.count(passages["10"]) == 2
    assert info["reranking_rows_outside_retrieval_corpus_before_overlap_filter"] == 2
    assert all(len(q.gold) == len(q.candidates) == 11 for q in rer.queries)
    swapped = [_row(0, [10], list(range(10, -1, -1))), *questions[1:]]
    changed, _ = _adapt(swapped, passages, retrieval, reranking)
    assert changed["rer"].doc_ids == rer.doc_ids and changed["rer"].doc_texts == rer.doc_texts
    assert changed["rer"].queries[0].gold != rer.queries[0].gold


def test_rubq_reference_verification_compares_texts_and_grades():
    passages = {str(i): f"текст {i}" for i in range(10)}
    retrieval = _task("ret", "retrieval", passages)
    reranking = _task("rer", "reranking", passages)
    q = Query("test_query0", "Вопрос 1?", tuple(range(10)), (),
              {i: int(i == 1) for i in range(10)}, "unused", "unused")
    reranking = replace(reranking, queries=(q,))
    source = [_row(1, [1], list(range(10)))]
    retrieval = replace(retrieval, queries=(replace(q, candidates=None, gold={1: 1}),))
    assert _verify_reference(source, passages, retrieval, reranking)["matched_test_questions_pools_and_grades"] == 1
    with pytest.raises(ValueError, match="reconstruction failed"):
        _verify_reference([_row(1, [2], list(range(10)))], passages, retrieval, reranking)
    with pytest.raises(ValueError, match="different text"):
        _verify_reference(source, {**passages, "1": "изменён"}, retrieval, reranking)


def test_duplicate_questions_union_source_gold_and_project_duplicate_paragraphs():
    paragraphs = {"1": "абзац", "2": "абзац", "3": " абзац", "4": "абзац "}
    ret = _task("ret", "retrieval", {"1": "абзац", "3": "абзац"})
    rer = _task("rer", "reranking", {})
    rows = [_row(7, [2], [2]), dict(_row(8, [3, 4], [3, 4]), question_text="Вопрос 7?")]
    tasks, info = _adapt(rows, paragraphs, ret, rer)
    assert len(tasks["ret"].queries) == 1
    q = tasks["ret"].queries[0]
    assert q.qid == "7" and q.gold == {0: 1, 1: 1}
    assert q.outside_gold == {"4": 1}
    assert info["retrieval_positive_uid_to_canonical_uid"] == {"7": {"2": "1"}}
    assert info["retrieval_merged_question_aliases"] == {"7": ["8"]}
