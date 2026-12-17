"""Check the exact cut accounting without rerunning the geometry."""
import csv
import unittest

import networkx as nx

from cut_identity import audit
import hybrid_index as hi


class TestCutIdentity(unittest.TestCase):
    def test_exact_budget(self):
        g = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
        g.add_edge(2, 3)
        labels = {i: i//3 for i in g}
        inserted = {(0, 4), (1, 5)}
        h = g.copy()
        h.add_edges_from(inserted)
        paths = [(0, 1, 2, 4), (1, 2, 3, 5)]
        self.assertEqual(audit(g, h, labels, inserted, paths),
                         dict(n=6, m=9, K=2, b=1, r=2, D=1, J=1, separated=2, goals=2))

    def test_disconnected_part_rejected(self):
        g = nx.path_graph(4)
        h = nx.cycle_graph(4)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            audit(g, h, {v: v % 2 for v in g}, {(0, 3)}, [(0, 1, 2, 3)])

    def test_saved_identity(self):
        with (hi.OUT / "identity.csv").open(newline="", encoding="utf-8") as src:
            data = list(csv.DictReader(src))
        runs = hi.load()
        self.assertEqual(len(data), len(hi.PANELS)*len(hi.METHODS))
        self.assertEqual({(r["panel"], r["method"]) for r in data},
                         {(p, m) for p in hi.PANELS for m in hi.METHODS})
        for r in data:
            rows = [s for s in runs if (s["panel"], s["method"]) == (r["panel"], r["method"])]
            a = {k: int(v) for k, v in r.items() if k not in ("panel", "method")}
            self.assertEqual(a["runs"], len(rows))
            self.assertEqual(a["K"], sum(s["k1"] for s in rows))
            self.assertEqual(a["goals"], sum(s["goals"] for s in rows))
            self.assertEqual(a["separated"], a["goals"] - sum(s["inside"] for s in rows))
            self.assertEqual(a["J"], sum(s["joint"] for s in rows))
            self.assertEqual(a["J"], a["separated"] - a["D"])
            self.assertEqual(a["J"], a["m"]-a["n"]+a["K"]-a["b"]-a["r"]-a["D"])
