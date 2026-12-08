from copy import deepcopy
import unittest

from research.model_representation.equivalent_graph import audit_graphs, compare, NLU, MT, METHODS


def graph(fallback):
    return {"files": {"config.json": str(fallback)}, "structure_sha256": str(fallback),
            "nodes": [{"id": "tokenize", "attributes": {"tokenizer": {"model_max_length": fallback,
                       "algorithm": "WordPiece"}, "max_length": 512}}],
            "ports": {"embedding": {"shape": [1, 2]}}, "unused_tensors": {}, "descriptors": {"context_length": 512}}


class EquivalentGraphs(unittest.TestCase):
    def test_narrow_projection_preserves_input_and_distinct_strict_signatures(self):
        a, b = graph(10**30), graph(512)
        old = deepcopy(a)
        result = audit_graphs(a, b)
        self.assertEqual(old, a)
        self.assertEqual(result["strict"], [a["structure_sha256"], b["structure_sha256"]])
        self.assertEqual(len(result["projected_sha256"]), 64)

    def test_other_changes_block_pair(self):
        for mutation in (
            lambda g: g["ports"]["embedding"].update(shape=[2, 1]),
            lambda g: g["nodes"][0]["attributes"].update(max_length=256),
            lambda g: g["nodes"][0]["attributes"]["tokenizer"].update(algorithm="BPE"),
            lambda g: g["descriptors"].update(context_length=128),
        ):
            with self.subTest(mutation=mutation):
                b = graph(512)
                mutation(b)
                with self.assertRaises(ValueError):
                    audit_graphs(graph(10**30), b)

    def test_orientation_and_ties(self):
        methods = {k: 0. for k in METHODS}
        entries = {NLU: {"predictions": {"t": methods}}, MT: {"predictions": {"t": dict(methods, static=-1., functional=1.)}}}
        result = compare(entries, {NLU: {"t": .7}, MT: {"t": .3}}, ["t"])
        self.assertAlmostEqual(result["tasks"]["t"]["observed_delta"], -.4)
        self.assertEqual(result["credit"]["static"], 1.)
        self.assertEqual(result["credit"]["functional"], 0.)
        self.assertEqual(result["credit"]["blocks"], .5)
