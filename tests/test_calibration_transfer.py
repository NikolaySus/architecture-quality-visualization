import unittest
from unittest.mock import patch

from research.model_representation import calibration_transfer as transfer


class TestCalibrationTransfer(unittest.TestCase):
    row = {"revision": "r", "package": "p", "sha256": "h", "family": "a"}

    def test_seal_includes_exact_revision_and_feature_identity(self):
        rows = {"a": self.row}
        transfer._validate_seal(rows, {"a": dict(self.row, predictions={})})
        for changed in ({}, {"a": self.row, "b": self.row},
                        {"a": dict(self.row, revision="q")}, {"a": dict(self.row, sha256="bad")},
                        {"a": dict(self.row, package="other")}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                transfer._validate_seal(rows, changed)

    def test_missing_seal_rejected_before_opening_labels(self):
        with patch.object(transfer, "_inputs", return_value=({"a": self.row}, {"a": None})), \
                patch.object(transfer.panel, "_target", side_effect=AssertionError("Opened labels before freeze")):
            with self.assertRaises(ValueError):
                transfer.transfer_targets(".", "blind", {})

    def test_features_exclude_targets(self):
        values = {"weights": .1}
        with patch.object(transfer, "_inputs", return_value=({"a": self.row}, {})), \
                patch.object(transfer, "_checked_package", return_value={}), \
                patch.object(transfer, "signals", return_value=values), \
                patch.object(transfer.panel, "_target", side_effect=AssertionError("Opened labels")):
            self.assertEqual(transfer.transfer_features(".", "blind"), {"a": dict(self.row, signals=values)})

    def test_retro_five_disjoint_real_revisions_if_available(self):
        root = transfer.panel.DEFAULT_WORK
        if not (root/"model_representation/equivalent_graph/frozen.json").is_file():
            self.skipTest("Local historical packages unavailable")
        data = transfer.transfer_features(root, "retrospective")
        self.assertEqual(len(data), 5)
        self.assertNotIn("ai-forever/sbert_large_nlu_ru", data)
        self.assertEqual(set(d["family"] for d in data.values()), {"sbert-ru-nlu", "deeppavlov-rubert", "minilm-e5-arctic"})


if __name__ == "__main__":
    unittest.main()
