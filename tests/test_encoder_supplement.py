import unittest
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from research.model_representation.supplemental import compare


class TestSameGraphControl(unittest.TestCase):
    def setUp(self):
        self.models = {
            name: {"structure": "same", "predictions":
                   {t: {"size": 10, "weight": w} for t in ("win", "lose", "tie")}}
            for name, w in [("a", 1.), ("b", 2.)]}
        self.labels = {"a": {"win": .1, "lose": .2, "tie": .1}, "b": {"win": .2, "lose": .1, "tie": .1}}

    def test_credits_and_order(self):
        rows = compare(self.models, self.labels)
        pair, = rows["pairs"]
        self.assertEqual(pair["tasks"]["lose"]["observed_delta"], -.1)
        self.assertEqual(pair["direction_totals"]["size"], dict(correct=0, incorrect=0, tied=2,
                                                               observed_tie=1, average_credit=.5))
        self.assertEqual(pair["direction_totals"]["weight"], dict(correct=1, incorrect=1, tied=0,
                                                                 observed_tie=1, average_credit=.5))
        self.assertEqual(compare(dict(reversed(list(self.models.items()))), self.labels), rows)

    def test_mismatched_graph_or_labels(self):
        self.models["a"]["structure"] = "another"
        with self.assertRaisesRegex(ValueError, "Cross-architecture"):
            compare(self.models, self.labels)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compare(self.models, {"a": self.labels["a"]})

    def test_bare_wordpiece_roundtrip(self):
        from research.model_representation.representation import runtime
        try:
            executable = runtime()
        except FileNotFoundError:
            self.skipTest("Pinned probe Python unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            source, view = Path(tmp)/"source", Path(tmp)/"derived"
            source.mkdir()
            (source/"vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nё\nЁ\nЕ\nдом\n", encoding="utf8")
            (source/"config.json").write_text(json.dumps({"model_type":"bert"}), encoding="utf8")
            (source/"tokenizer_config.json").write_text('{"do_lower_case":false}', encoding="utf8")
            shutil.copytree(source, view)
            dst = Path(tmp)/"audit.json"
            cmd = [str(executable), "-X", "utf8", "-m", "research.model_representation.supplemental_tokenizer",
                   str(source), str(view), str(dst)]
            subprocess.run(cmd, check=True)
            audit = json.loads(dst.read_bytes())
            self.assertEqual(audit["tokens"], 9)
            self.assertGreater(audit["distinct_inputs"], 72)
            self.assertFalse((source/"tokenizer.json").is_file())
            subprocess.run(cmd, check=True)
            self.assertEqual(json.loads(dst.read_bytes()), audit)


if __name__ == "__main__":
    unittest.main()
