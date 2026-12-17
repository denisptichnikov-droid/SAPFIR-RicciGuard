"""Joint success is stricter than a correct symbolic answer in these examples."""
import csv
import unittest

import external as ex
from review_v04 import joint


class JointTests(unittest.TestCase):
    def test_correct_with_inserted_edge_retained(self):
        # A competing first edge stays internal but the competing second step
        # crosses a group boundary, so only the gold object is reachable.
        questions = [(0, "p", 1, "s", 2), (5, "p", 1, "s", 2)]
        edits = [(0, "p", 3)]
        facts = [(0, "p", 1), (1, "s", 2), (3, "s", 4), (5, "p", 1)] + edits
        labels = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
        status = ex.statuses(facts, questions, labels)
        first = joint.flags(labels, questions, [0], edits, status)
        self.assertEqual(first["all"], (True, False))
        self.assertEqual(first["joint"], (False,))
        labels[3] = 1
        status = ex.statuses(facts, questions, labels)
        second = joint.flags(labels, questions, [0], edits, status)
        counts = joint.paired_counts(first, second)
        self.assertEqual(counts["target_disagree"], 0)
        self.assertEqual(counts["joint_disagree"], 1)
        self.assertEqual(counts["hybrid_target_joint_disagree"], 1)
        with self.assertRaises(ValueError):
            joint.flags(labels, questions, [1], edits, status)

    def test_reconstruct_paired_summary(self):
        with (joint.OUT / "joint_runs.csv").open(newline="", encoding="utf-8") as f:
            runs = list(csv.DictReader(f))
        with (joint.OUT / "joint_summary.csv").open(newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        self.assertEqual((len(runs), len(saved)), (704, 44))
        for r in runs:
            for key in r.keys() - {"dataset", "method", "reference"}:
                r[key] = float(r[key]) if key == "q" else int(r[key])
            self.assertEqual(r["target_n"], 48)
            self.assertEqual(r["joint_n"], 48)
            self.assertEqual(r["all_n"], {"geo": 247, "twowiki": 227}[r["dataset"]])
            if r["reference"].startswith("matched_"):
                self.assertEqual(r["k_ref"], r["k_hybrid"])
            for key in ("hybrid", "ref", "n", "disagree"):
                self.assertEqual(r["all_" + key], r["target_" + key] + r["other_" + key])
            for key in ("hybrid", "ref"):
                self.assertLessEqual(r["joint_" + key], min(r[key + "_kept"], r[key + "_cut"]))
            self.assertLessEqual(r["target_disagree"], r["target_status_disagree"])
        for actual, expected in zip(joint.summarize(runs), saved, strict=True):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in actual.items():
                if isinstance(value, str):
                    self.assertEqual(value, expected[key])
                else:
                    self.assertAlmostEqual(value, float(expected[key]), places=6)


if __name__ == "__main__":
    unittest.main()
