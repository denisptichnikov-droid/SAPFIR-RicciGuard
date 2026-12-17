"""Transfer protocol checks without network access."""
import csv
import unittest
from collections import Counter

import networkx as nx

import green_hotpot as hp


class GreenHotpotTests(unittest.TestCase):
    def test_population_and_exhaustive_edits(self):
        counts = Counter()
        observed = set()
        for seed, doc in hp.questions():
            observed.add(doc["id"])
            g, u, v = hp.prepare(seed, doc)
            cases = list(hp.cases(g, u, v))
            self.assertEqual(len(cases), 8 - len(set(g[u]) - {v}))
            self.assertEqual(len(cases), len({w for w, *_ in cases}))
            self.assertTrue(cases)
            for w, bridge, leaf, feasible in cases:
                self.assertNotIn(w, {u, v})
                self.assertFalse(g.has_edge(u, w))
                h = g.copy()
                h.add_edge(u, w)
                self.assertEqual(bridge, hp.pair(u, w) in
                                 {hp.pair(i, j) for i, j in nx.bridges(h)})
                self.assertEqual(leaf, min(h.degree(u), h.degree(w)) == 1)
                self.assertEqual(feasible, nx.has_path(g, u, v))
                counts["leaf" if leaf else "internal" if bridge else "other"] += 1
                counts["reachable"] += feasible
        self.assertEqual(len(observed), 83)
        self.assertEqual(counts, {"leaf": 35, "internal": 42, "other": 404, "reachable": 431})

    def test_top_ties_and_relabelling(self):
        values = {(0, 1): 3, (0, 2): 5, (0, 3): 5}
        self.assertEqual(hp.first(values, (0, 1)), 0)
        self.assertEqual(hp.first(values, (0, 3)), 0.5)
        self.assertEqual(sum(hp.first(values, edge) for edge in values), 1)
        values[(0, 1)] = 6
        self.assertEqual(hp.first(values, (0, 1)), 1)

    def test_macro_average_over_questions(self):
        # Two edits on one question must not double its influence.
        def result(seed, success):
            scores = {m: dict(top=success, joint=success, post=success, cut=success)
                      for m in ("re", "leiden")}
            return seed, ("all",), True, scores
        rows = list(hp.summary([result(1, 0), result(1, 0), result(2, 1)]))
        self.assertEqual(rows[0]["top1_pct"], "50.000000")
        self.assertEqual(rows[0]["joint_pct"], "50.000000")
        self.assertEqual(rows[1]["top1_pct"], "")

    def test_published_transfer(self):
        with hp.OUT.open(encoding="utf-8", newline="") as stream:
            published = list(csv.DictReader(stream))
        actual = [{k: str(v) for k, v in r.items()} for r in hp.summary(hp.run())]
        self.assertEqual(actual, published)
        by_key = {(r["group"], r["method"]): r for r in published}
        for g in ("bridge", "internal_bridge", "leaf_bridge"):
            self.assertEqual(by_key[g, "entropy"]["top1_pct"], by_key[g, "bridge"]["top1_pct"])
        self.assertEqual(by_key["bridge", "entropy_last"]["top1_pct"], "0.000000")
