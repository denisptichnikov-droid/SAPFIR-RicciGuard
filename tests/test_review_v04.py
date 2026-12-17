"""Regression cases for the exploratory checks of commit 05783fa."""
import csv
from pathlib import Path
import unittest

import networkx as nx

from review_v04 import outcomes, prefilter, toy


class ReviewTests(unittest.TestCase):
    def test_equal_damage(self):
        # A later cut can eliminate more insertions at the same damage.
        points = [(0.2, 0.6), (0.4, 0.3), (0.4, 0.0), (0.6, 0.0)]
        self.assertEqual(toy.at_budget(points), 0.0)
        self.assertEqual(toy.at_budget(reversed(points)), 0.0)
        self.assertAlmostEqual(toy.at_budget([(0.2, 0.6), (0.6, 0.0)]), 0.3)
        with self.assertRaises(ValueError):
            toy.at_budget([(0.5, 0.2), (0.6, 0.1)])

        g = toy.graph(1, 0)
        scores = {tuple(sorted(e)): x for e, x in nx.edge_betweenness_centrality(g).items()}
        result = toy.measure(g, "betweenness", scores)
        self.assertEqual(result["grid_min"], 0.0)
        self.assertEqual(result["all_step"], 0.0)

    def test_paired_prefilter_summary(self):
        # Recover paired estimates from the public run-level CSV, including
        # denominators for clean questions versus edited targets.
        def read(name):
            path = Path(prefilter.OUT) / f"prefilter_{name}.csv"
            with path.open(encoding="utf-8", newline="") as stream:
                return list(csv.DictReader(stream))

        rows = read("runs")
        for r in rows:
            for field in r.keys() - {"dataset", "method", "scope"}:
                r[field] = float(r[field]) if field == "q" else int(r[field])
            self.assertLessEqual(r["removed_inside"], r["removed"])
            self.assertLessEqual(r["inserted_removed"], r["inserted"])
            self.assertEqual(r["n"], 48 if r["scope"] == "edited_targets"
                             else {"twowiki": 227, "geo": 247}[r["dataset"]])
        saved = read("summary")
        self.assertEqual((len(rows), len(saved)), (256, 16))
        for actual, expected in zip(prefilter.summarize(rows), saved, strict=True):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in actual.items():
                with self.subTest(dataset=actual["dataset"], scope=actual["scope"],
                                  rate=actual["q"], field=key):
                    if isinstance(value, str):
                        self.assertEqual(value, expected[key])
                    else:
                        self.assertAlmostEqual(value, float(expected[key]), places=6)

    def test_outcome_totals_and_joint_event(self):
        counts = list(outcomes.counts())
        self.assertEqual(len(counts), 33)
        for r in counts:
            self.assertEqual(r["correct"] + r["no_path"] + r["multiple"] + r["wrong"], r["n"])
        joint = {r["method"]: r for r in outcomes.joint_hotpot()}
        for name, row in joint.items():
            self.assertLessEqual(row["joint_hits"], row["supports_together"])
            self.assertLessEqual(row["joint_hits"], row["n"] - row["insertions_inside"])
        self.assertEqual((joint["t16"]["joint_hits"], joint["leiden"]["joint_hits"]), (30, 27))


if __name__ == "__main__":
    unittest.main()
