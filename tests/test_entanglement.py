"""Independent small-graph checks, and reconciliation with the paired fixture."""
import csv
import math
import unittest

import networkx as nx
import numpy as np

import entropy_pilot as ep
from entanglement import GaussianGraph


def short_term(g, labels, mu):
    d = dict(g.degree(weight="weight"))
    return sum(0.5 * w**2 / ((mu + d[u]) * (mu + d[v]))
               for u, v, w in g.edges.data("weight", default=1) if labels[u] != labels[v])


class FieldTests(unittest.TestCase):
    def test_isolated_regions_and_complement(self):
        g = nx.disjoint_union(nx.path_graph(3), nx.path_graph(2))
        field = GaussianGraph(g)
        self.assertAlmostEqual(field.renyi2([0, 1, 2]), 0)
        self.assertAlmostEqual(field.mutual_information([0], [3]), 0)
        self.assertAlmostEqual(field.renyi2([]), 0)
        self.assertAlmostEqual(field.renyi2(g), 0)
        self.assertAlmostEqual(field.renyi2([0]), field.renyi2([1, 2, 3, 4]))
        self.assertAlmostEqual(field.mutual_information([0], [1, 2, 3, 4]),
                               2 * field.renyi2([0]))
        self.assertGreater(field.mutual_information([0], [2]), 0)

    def test_one_link_and_response(self):
        g = nx.Graph()
        g.add_edge(7, 42, weight=2.5)
        mu = 0.3
        f = GaussianGraph(g, mu)
        self.assertAlmostEqual(f.renyi2([7]), -0.5 * math.log1p(-(2.5/(2.5 + mu))**2))
        self.assertAlmostEqual(f.response([7], [42])[0, 0], 2.5 / (mu * (mu + 5)))
        self.assertEqual(f.edge_scores({7: 0, 42: 1})["share"][7, 42], 1.)

    def test_equal_cut_weight_different_channels(self):
        for p in (0.5, 0.9):
            g = nx.Graph()
            g.add_weighted_edges_from([(0, 1, 1), (2, 3, 1), (0, 2, p), (1, 3, p),
                                       (0, 3, 1-p), (1, 2, 1-p)])
            self.assertEqual(nx.cut_size(g, {0, 1}, weight="weight"), 2)
            expected = -0.5 * (math.log(0.75) + math.log1p(-((2*p-1)/4)**2))
            self.assertAlmostEqual(GaussianGraph(g).renyi2([0, 1]), expected)

    def test_loop_expansion_and_scaling(self):
        g = nx.cycle_graph(6)
        g.add_edge(1, 3, weight=2)
        f = GaussianGraph(g, 3)
        labels = {v: v // 2 for v in g}
        w = nx.to_numpy_array(g)
        p = w / (w.sum(axis=1, keepdims=True) + 3)
        within = p.copy()
        for u, v in g.edges:
            if labels[u] != labels[v]:
                within[u, v] = within[v, u] = 0
        value = sum((np.trace(np.linalg.matrix_power(p, n))
                     - np.trace(np.linalg.matrix_power(within, n))) / (2*n)
                    for n in range(2, 80))
        self.assertAlmostEqual(f.coupling(labels), value, places=12)
        for u, v in g.edges:
            g[u][v]["weight"] = 4 * g[u][v].get("weight", 1)
        self.assertAlmostEqual(GaussianGraph(g, 12).coupling(labels), value, places=12)

    def test_exact_edge_updates_against_recomputation(self):
        g = nx.Graph()
        g.add_weighted_edges_from([(1, 4, .4), (4, 9, 2.5), (9, 1, 1.1),
                                   (9, 11, 3.2), (11, 12, 0.7)])
        labels = {1: 0, 4: 0, 9: 1, 11: 2, 12: 2}
        for mu in (0.1, 1, 4):
            f = GaussianGraph(g, mu)
            scores = f.edge_scores(labels)
            for u, v in g.edges:
                e = tuple(sorted((u, v)))
                h = g.copy()
                h.remove_edge(u, v)
                after = GaussianGraph(h, mu)
                self.assertAlmostEqual(scores["delta"][e], f.coupling(labels)
                                       - after.coupling(labels), places=11)
                self.assertAlmostEqual(scores["short"][e], short_term(g, labels, mu)
                                       - short_term(h, labels, mu), places=11)
                fraction = (after.mutual_information([u], [v])
                            / f.mutual_information([u], [v]))
                self.assertAlmostEqual(scores["share"][e], 1 - fraction, places=10)
                if not nx.has_path(h, u, v):
                    self.assertAlmostEqual(scores["share"][e], 1)
                else:
                    self.assertLess(scores["share"][e], 1)

    def test_input_validation(self):
        g = nx.path_graph(3)
        for mu in (0, -1, np.inf, np.nan):
            self.assertRaises(ValueError, GaussianGraph, g, mu)
        f = GaussianGraph(g)
        self.assertRaises(ValueError, f.renyi2, [10])
        self.assertRaises(ValueError, f.mutual_information, [0], [0, 1])
        self.assertRaises(ValueError, f.coupling, {1: 0})
        self.assertRaises(ValueError, GaussianGraph, g.to_directed())
        for bad in (-1, np.inf, np.nan):
            g[0][1]["weight"] = bad
            self.assertRaises(ValueError, GaussianGraph, g)


class PilotTests(unittest.TestCase):
    def test_ranking_ties(self):
        keys = [(0, i) for i in range(1, 21)]
        self.assertEqual(ep.detection(dict.fromkeys(keys, 1), set(keys[:2])), (0.5, 0.1))
        self.assertEqual(ep.detection(dict(zip(keys, range(20))), {keys[-1]}), (1, 1))

    def test_fixed_k_and_reference_rows(self):
        def read(name, folder=ep.OUT):
            with (folder / name).open(encoding="utf-8", newline="") as file:
                return list(csv.DictReader(file))

        rows = read("runs.csv")
        original = read("runs.csv", ep.gs.OUT)
        for r in rows:
            self.assertLessEqual(int(r["joint"]), min(int(r["post"]), int(r["separated"])))
            if r["method"] in {"leiden", "t16", "t16_matched", "t16_pre"}:
                self.assertIn(r, original)
        self.assertEqual(list(ep.summarize(rows)), read("summary.csv"))
        self.assertEqual(list(ep.summarize_detection(read("detection.csv"))),
                         read("detection_summary.csv"))
        self.assertRaises(ValueError, list, ep.summarize(rows[:-1]))
        self.assertEqual(len(read("text_units.csv")), 42)

    def test_text_unit_retains_shared_evidence(self):
        g = nx.path_graph(3)
        data = (g, {}, {}, {(0, 1): {10, 11}, (1, 2): {11}})
        a, b = ep.text_unit_shifts(data)
        self.assertEqual((a["removed"], b["removed"]), (0, 1))
        self.assertEqual(float(a["delta"]), 0)
        self.assertEqual(len(g.edges), 2)
