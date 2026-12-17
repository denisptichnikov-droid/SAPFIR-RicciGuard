"""Check the random ranking control against stored HotpotQA outcomes."""
import csv
import unittest

from review_v04 import hotpot_random as hp


class HotpotRandomTest(unittest.TestCase):
    def test_support_is_not_joint_success(self):
        support, insert = (0, 1), (0, 2)
        self.assertEqual(hp.outcomes({0: 0, 1: 0, 2: 0}, support, insert), (True, False))
        self.assertEqual(hp.outcomes({0: 0, 1: 0, 2: 1}, support, insert), (True, True))
        self.assertEqual(hp.outcomes({0: 0, 1: 1, 2: 1}, support, insert), (False, False))
        with hp.OUT.open(encoding="utf-8") as f:
            rows = {r["metric"]: r for r in csv.DictReader(f)}
        self.assertEqual(set(rows), set(hp.METRICS))
        self.assertEqual(int(rows["auc_support"]["questions"]), 65)
        for metric, counts in (("pair", (53, 42)), ("joint", (30, 27))):
            row = rows[metric]
            self.assertEqual(int(row["questions"]), 106)
            self.assertEqual(int(row["repeats"]), hp.REPEATS)
            for name, count in zip(("t16", "leiden"), counts, strict=True):
                value = 100 * count / 106
                self.assertAlmostEqual(float(row[name + "_value"]), value, places=5)
                self.assertAlmostEqual(float(row[name + "_delta"]), value - float(row["random_mean"]), places=5)
