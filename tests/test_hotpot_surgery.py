"""Audit shared perturbations and per-question metrics on the HotpotQA projection."""
import csv
import unittest

import numpy as np

import hotpot_surgery as hs


def saved(name):
    with (hs.OUT / f"{name}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class TestHotpotSurgery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = hs.source()
        cls.rows = [{k: v if k in ("id", "method") else int(v) for k, v in r.items()}
                    for r in saved("runs")]

    def test_shared_edits(self):
        self.assertEqual(len(self.rows), 106 * 3 * 6)
        attacks = {}
        for i, d in enumerate(self.docs):
            graphs, pair, added = hs.prepare(d, i)
            self.assertIsNotNone(added)
            a, b = added
            self.assertIn(a, pair)
            self.assertNotIn(b, pair)
            self.assertFalse(any(g.has_edge(a, b) for g in graphs.values()))
            attacks[8000+i] = (d["id"], *pair, a, b)
        for r in self.rows:
            self.assertEqual(attacks[r["seed"]], tuple(r[k] for k in (
                "id", "support1", "support2", "anchor", "distractor")))

    def test_exclusion(self):
        d = dict(self.docs[0])
        a, b = d["positive"]
        # Each graph has eligible edits separately, but their union has none.
        d["edges1"] = [(a, v) for v in range(10) if v not in (a, b)]
        d["edges"] = []
        d["edges3"] = [(b, v) for v in range(10) if v not in (a, b)]
        self.assertIsNone(hs.prepare(d, 0)[2])
        self.assertEqual(list(hs.evaluate([d])), [])

    def test_joint_and_groups(self):
        controls = {(r["seed"], r["knn"]): (r["k0"], r["k1"])
                    for r in self.rows if r["method"] == "leiden"}
        self.assertEqual(len(controls), 106*3)
        for r in self.rows:
            self.assertEqual(controls[r["seed"], r["knn"]], (r["k0"], r["k1"]))
            self.assertTrue(all(r[m] in (0, 1) for m in hs.METRICS))
            self.assertEqual(r["joint"], r["post"]*r["separated"])
        # Recompute actual cuts on the first observation at all densities.
        self.assertEqual(list(hs.evaluate(self.docs[:1])), self.rows[:3*6])

    def test_paired_summary(self):
        summary = saved("summary")
        self.assertEqual(len(summary), 3*6*4)
        self.assertEqual([{k: str(v) for k, v in r.items()}
                          for r in hs.summarize(self.rows, 106)], summary)
        matched = {(r["seed"], r["method"]): r["joint"] for r in self.rows if r["knn"] == 2}
        diff = np.array([matched[s, "flow"]-matched[s, "leiden"] for s in range(8000, 8106)])
        self.assertEqual(diff.sum(), 2)
        draws = np.random.default_rng(41312).multinomial(106, [1/106]*106, size=10000)
        lo, hi = np.quantile(100*(draws @ diff)/106, [.025, .975])
        row, = [r for r in summary if (r["knn"], r["method"], r["metric"]) == ("2", "flow", "joint")]
        self.assertAlmostEqual(float(row["lo_pp"]), lo, places=6)
        self.assertAlmostEqual(float(row["hi_pp"]), hi, places=6)
