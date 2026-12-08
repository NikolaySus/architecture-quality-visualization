from itertools import combinations
import math
from statistics import fmean
import unittest

from research.model_representation.rank_scale_anchors import chance, historical_ap


class TaskOnlyAnchors(unittest.TestCase):
    def test_uniform_permutation_by_exhaustive_binary_masks(self):
        # Each mask with m positives occurs m! (n-m)! times in the full set of permutations.
        for n in (1, 2, 3, 5, 9, 12):
            for m in range(n+1):
                ideal = sum(1 / math.log2(i + 1) for i in range(1, min(m, 10) + 1))
                dcgs, aps = [], []
                for ranked in combinations(range(1, n+1), m):
                    dcgs.append(sum(1/math.log2(i+1) for i in ranked if i <= 10) / ideal if m else 0.)
                    aps.append(fmean(j/i for j, i in enumerate(ranked, start=1)) if m else 0.)
                with self.subTest(n=n, m=m):
                    self.assertAlmostEqual(chance(n, m, "ndcg_at_10"), fmean(dcgs), places=14)
                    self.assertAlmostEqual(chance(n, m, "historical_ap"), fmean(aps), places=14)

    def test_grouped_ap_at_thresholds(self):
        self.assertEqual(historical_ap([1, 1, 1, 1], [0, 1, 1, 0]), .5)
        self.assertEqual(historical_ap([1, 0], [0, 0]), 0.)
        # One true positive at the top threshold, two tied candidates at the middle
        # threshold. Area under the stepwise precision-recall curve is 1/2 + 1/3.
        self.assertAlmostEqual(historical_ap([1, 0, 2, 1], [0, 0, 1, 1]), 5/6)
        self.assertAlmostEqual(historical_ap([1, 0, 2, 1], [1, 0, 1, 0]), 5/6)

    def test_inconsistent_inputs_fail(self):
        for n, m in ((2, 3), (0, 1), (-1, 0), (2, -.1)):
            with self.assertRaises(ValueError):
                chance(n, m, "historical_ap")
        with self.assertRaises(ValueError):
            chance(2, 1, "unknown")
        with self.assertRaises(ValueError):
            historical_ap([float("nan")], [1])
