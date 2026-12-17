"""Verify filter rounding, matched group counts and paired HotpotQA summaries."""
import csv
import unittest

import networkx as nx

import hotpot_filter as hf


def saved(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class TestHotpotFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [{k: v if k in ("id", "method") else int(v) for k, v in r.items()}
                    for r in saved(hf.OUT / "runs.csv")]

    def test_rounding_and_ties(self):
        g = nx.cycle_graph(10)
        # 0.05 * 10 is 0.5, rounded to the nearest even integer.
        self.assertEqual(hf.partition(g, dict.fromkeys(g.edges, 1.), 42)[2], [])
        g.add_edge(0, 3)
        scores = dict.fromkeys(reversed(list(g.edges)), 1.)
        self.assertEqual(hf.partition(g, scores, 42)[2], [(0, 1)])
        scores[0, 3] += 1e-14
        self.assertEqual(hf.partition(g, scores, 42)[2], [(0, 3)])
        self.assertEqual(g.number_of_edges(), 11)

    def test_matched_k_and_baseline(self):
        baseline = {(int(r["seed"]), int(r["knn"])): r
                    for r in saved(hf.hs.OUT / "runs.csv") if r["method"] == "leiden"}
        groups = {}
        self.assertEqual(len(self.rows), 106*3*5)
        for r in self.rows:
            key = r["seed"], r["knn"]
            self.assertEqual(r["joint"], r["post"]*r["separated"])
            self.assertEqual(r["id"], baseline[key]["id"])
            if r["method"] == "leiden":
                for field in ("k0", "k1", *hf.hs.METRICS):
                    self.assertEqual(r[field], int(baseline[key][field]))
            else:
                pair = key, r["method"].split("_")[0]
                kk = r["k0"], r["k1"]
                self.assertEqual(groups.setdefault(pair, kk), kk)
        self.assertEqual(list(hf.evaluate(hf.hs.source()[:1])), self.rows[:15])

    def test_budget_by_density(self):
        for k, (before, after) in enumerate([(0, 1), (103, 105), (103, 106)], 1):
            for name in hf.SCORES:
                rows = [r for r in self.rows if r["method"] == name+"_filter" and r["knn"] == k]
                self.assertEqual(sum(r["drop0"] for r in rows), before)
                self.assertEqual(sum(r["drop1"] for r in rows), after)
                for r in rows:
                    self.assertEqual(r["drop0"], round(.05*r["edges"]))
                    self.assertEqual(r["drop1"], round(.05*(r["edges"]+1)))
                    self.assertLessEqual(r["flagged"], r["drop1"])

    def test_summary_and_overlap(self):
        ids = hf.microsoft_ids()
        self.assertEqual(len(ids), 83)
        summary = list(hf.summarize(self.rows, ids))
        self.assertEqual(len(summary), 2*3*6*4)
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in summary],
                         saved(hf.OUT / "summary.csv"))
        for r in summary:
            self.assertEqual(r["questions"], 83 if r["panel"] == "ms_overlap" else 106)
            self.assertAlmostEqual(float(r["delta_pp"]),
                                   100*(r["count"]-r["ref_count"])/r["questions"], places=6)
