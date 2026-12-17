"""Verify the Microsoft GraphRAG projection, paired design and published counts."""
import csv
import unittest

import networkx as nx

import graphrag_surgery as gs


class TestGraphRAGSurgery(unittest.TestCase):
    def test_graph_and_provenance(self):
        g, types, units, support = gs.graph_data()
        self.assertEqual((len(g), len(g.edges), nx.number_connected_components(g)),
                         (560, 935, 8))
        self.assertEqual(sum(1 for _ in nx.bridges(g)), 244)
        self.assertEqual(set(g.edges), set(support))
        self.assertEqual(len(set().union(*units.values())), 42)
        self.assertEqual(sum(not types[v] for v in g), 32)

    def test_same_type_edits_and_shared_support(self):
        data = gs.graph_data()
        g, types, units, support = data
        components = {u: i for i, c in enumerate(nx.connected_components(g)) for u in c}
        for seed in gs.SEEDS:
            questions = gs.sample(data, seed)
            self.assertEqual(len(questions), gs.COUNT)
            self.assertEqual(len({u for u, _, _, _ in questions}), gs.COUNT)
            self.assertEqual(len({gs.pair(u, w) for u, _, _, w in questions}), gs.COUNT)
            for u, v, z, w in questions:
                self.assertEqual(len({u, v, z, w}), 4)
                self.assertTrue(support[gs.pair(u, v)] & support[gs.pair(v, z)])
                self.assertFalse(g.has_edge(u, w))
                self.assertEqual(components[u], components[w])
                self.assertTrue(types[v] and types[v] == types[w])
                self.assertTrue(units[u].isdisjoint(units[w]))

    def test_joint_is_not_marginal(self):
        qs = [(0, 1, 2, 3), (3, 4, 5, 6)]
        a = dict.fromkeys(range(7), 0)
        b = {0: 0, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}
        m = gs.measure(qs, a, b)
        self.assertEqual((m["clean"], m["post"], m["separated"], m["joint"]), (2, 1, 1, 0))

    def test_paired_summary_and_k(self):
        def read(name):
            with (gs.OUT / name).open(encoding="utf-8", newline="") as file:
                return list(csv.DictReader(file))
        rows = read("runs.csv")
        self.assertEqual(len(rows), len(gs.SEEDS)*len(gs.METHODS))
        for r in rows:
            self.assertEqual(int(r["n"]), gs.COUNT)
            self.assertLessEqual(int(r["joint"]), min(int(r["post"]), int(r["separated"])))
        expected = list(gs.summary(rows))
        self.assertEqual(read("summary.csv"), [{k: str(v) for k, v in r.items()} for r in expected])
        for r in expected:
            if r["baseline"].endswith("_matched") and r["metric"] in ("k0", "k1"):
                self.assertEqual(float(r["delta"]), 0)
