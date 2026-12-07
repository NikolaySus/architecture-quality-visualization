from hashlib import sha256
from unittest import TestCase

import numpy as np

from research.rumteb_benchmark_selection.task_data import Query, Task
from research.rumteb_benchmark_selection.task_lemma_external import (
    _compact, _score, _take, dense_metric, selected_groups,
)


class ExternalPredictionControlTests(TestCase):
    def test_group_selection_is_order_independent_and_keeps_all_group_members(self):
        groups = ["group/я", "group/б", "group/я", "group/в"]
        prefix = "lemma-quality-control-v1/"
        expected = sorted(set(groups), key=lambda g: (sha256((prefix + g).encode()).hexdigest(), g))[:2]
        self.assertEqual(selected_groups(groups, 2, prefix), expected)
        self.assertEqual(selected_groups(groups[::-1], 2, prefix), expected)
        with self.assertRaises(ValueError):
            selected_groups(groups, 4, prefix)
        task = Task("r", "reranking", "map_at_1000", "test", tuple(map(str, range(5))),
                    ("a", "b", "c", "d", "e"),
                    tuple(Query(str(i), "тест", (4, i), (), {i: 1}, "external", g) for i,g in enumerate(groups)), {})
        sample = {q.qid: {"group": q.group} for q in task.queries if q.group in expected}
        result = _compact(task, sample)
        self.assertEqual([q.qid for q in result.queries], list(sample))
        for q in result.queries:
            self.assertEqual([result.doc_ids[i] for i in q.candidates], ["4", q.qid])
            self.assertEqual([result.doc_ids[i] for i in q.gold], [q.qid])

    def test_full_idcg_and_ties_use_the_same_external_scale(self):
        self.assertAlmostEqual(dense_metric(np.array([3., 1.]), [0], 1, "ndcg_at_10"), 1/(1+1/np.log2(3)))
        self.assertAlmostEqual(dense_metric(np.array([1., 1.]), [1], 1, "ndcg_at_10"), 0.5)
        self.assertEqual(dense_metric(np.array([2., 3.]), [], 3, "ndcg_at_10"), 0.)
        self.assertEqual(dense_metric(np.array([2., 3.]), [1], 0, "map_at_1000"), 1.)

    def test_split_vector_coordinates_and_structural_features(self):
        old = np.array([[1., 0.], [0., 1.]], dtype="f4")
        new = np.array([[1., 0.], [0., 1.]], dtype="f4")
        np.testing.assert_array_equal(_take(old, new, np.array([1, -1, -2])), [[0., 1.], [1., 0.], [0., 1.]])
        q = Query("q", "очень-очень хорошо", None, (1,), {0: 1}, "external", "g", {"outside":1})
        task = Task("t", "retrieval", "ndcg_at_10", "test", ("a","b"), ("да","нет нет"), (q,), {})
        expected = {"q": {"group":"g", "pool_size":1, "nrel":1, "nrel_outside":1}}
        out = {}
        _score(task, old, new, (np.arange(2), np.array([-1])), np.array([1, 2]), expected, "m", out)
        self.assertEqual(out["q"]["doclen_mean"], 1.)
        self.assertEqual(out["q"]["qlen"], 2)
        self.assertAlmostEqual(out["q"]["targets"]["m"], 1/(1+1/np.log2(3)))
