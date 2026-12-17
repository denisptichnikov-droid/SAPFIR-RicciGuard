"""Independent identities, counterexamples and paired result checks for GreenGuard."""
import csv
import gzip
import unittest

import networkx as nx
import numpy as np

from entanglement import GaussianGraph
from green_ablation import controls
from green_benchmark import OUT, SOURCES, draw, ranking, source
from green_budget import allocate, expected, summarize as summarize_budget
from green_guard import pair, response_scores, scores
from green_summary import summarize
from multiscale import multiscale


class GreenTests(unittest.TestCase):
    def test_exact_response_on_weighted_graph(self):
        g = nx.Graph()
        g.add_weighted_edges_from([(1, 5, 2.), (5, 7, .3), (7, 1, .9),
                                   (7, 8, .4), (8, 11, 1.5)])
        for mu in (.2, 1., 3.):
            f = GaussianGraph(g, mu)
            G, trace, residual = response_scores(f)
            for u, v in g.edges:
                e = pair(u, v)
                i, j = f.index[u], f.index[v]
                h = g.copy()
                h.remove_edge(u, v)
                after = GaussianGraph(h, mu).green
                diff = after - f.green
                self.assertAlmostEqual(trace[e], np.trace(diff), places=11)
                self.assertAlmostEqual(trace[e], np.linalg.norm(diff), places=11)
                self.assertAlmostEqual(residual[e],
                                       -after[i, j]/np.sqrt(after[i, i]*after[j, j]), places=11)
                other = [k for k in range(len(g)) if k not in (i, j)]
                # Each unordered pair losing response appears in two orientations.
                self.assertAlmostEqual(G[e], np.maximum(-diff[np.ix_(other, other)], 0).sum()/2,
                                       places=11)

    def test_chain_and_isomorphic_leaves(self):
        s = scores(nx.path_graph(4))
        self.assertAlmostEqual(s["green"][1, 2], 1/21)
        self.assertEqual(s["green"][0, 1], 0)
        self.assertAlmostEqual(s["forest"][0, 1], 47/84)
        self.assertAlmostEqual(s["forest"][1, 2], 10/21)
        self.assertEqual(set(s["entropy"].values()), {1.})
        for values in scores(nx.star_graph(20)).values():
            self.assertEqual(len(set(values.values())), 1)
            self.assertEqual(ranking(values, {(0, 1)}, values), (.5, .05, .05))

    def test_curvature_and_geometry_preserving_change(self):
        g = nx.disjoint_union(nx.cycle_graph(6), nx.path_graph(2))
        g.add_node(91)
        s = scores(g)
        self.assertEqual(s["ricci"], {k: round(v, 12) for k, v in multiscale(g)["t16"].items()})
        g[0][1]["description"] = "changed attribute, identical topology"
        self.assertEqual(s, scores(g))

    def test_control_and_budget(self):
        self.assertEqual(allocate([0, 1, 9], 4), [0, 1, 3])
        np.testing.assert_allclose(allocate([7, 8, 9], 1), [1/3]*3, rtol=1e-14)
        v = {(0, j): 1 for j in range(10)}
        self.assertAlmostEqual(expected(list(v), v, {(0, 1)}, 1.5), .15)
        self.assertAlmostEqual(expected(list(v), v, set(v), 1.5), 1.5)
        g = nx.cycle_graph(5)
        g.add_edge(4, 5)
        raw = scores(g)
        self.assertEqual(max(controls(raw)["bridges_first_ricci"],
                             key=controls(raw)["bridges_first_ricci"].get), (4, 5))
        self.assertLess(raw["entropy_last"][4, 5], min(v for e, v in raw["entropy_last"].items()
                                                        if e != (4, 5)))

    def test_real_graph_scenarios(self):
        for name in SOURCES:
            g, paths = source(name)
            self.assertGreater(len(paths), 0)
            for case, n, bridges in [("bridge", 1, 1), ("leaf", 1, 1), ("triangle", 1, 0),
                                     ("paired", 2, 0), ("shortcut", 1, 0), ("mixed", 4, 2)]:
                data = draw(name, case, 41001)
                if data is None:
                    self.assertIn(case, ("mixed", "bridge"))
                    self.assertTrue(nx.is_connected(g))
                    continue
                _, q = data
                additions = {pair(u, w) for u, v, z, w in q}
                h = g.copy()
                h.add_edges_from(additions)
                self.assertEqual(len(h.edges) - len(g.edges), n)
                self.assertEqual(len(additions & {pair(*e) for e in nx.bridges(h)}), bridges)
        g, q = draw("carol", "+dulce", 41001)
        u, _, _, w = q[0]
        self.assertFalse(nx.has_path(g, u, w))


class PairedTables(unittest.TestCase):
    def test_all_archived_trials(self):
        for name, result in zip(("summary.csv", "paired.csv", "indexes.csv"), summarize()):
            with (OUT/name).open(encoding="utf-8", newline="") as file:
                self.assertEqual(list(csv.DictReader(file)),
                                 [{k: str(v) for k, v in row.items()} for row in result])

    def test_budget_totals(self):
        rows = []
        for panel in ("indexes", "musique"):
            with gzip.open(OUT/f"budget_{panel}.csv.gz", "rt", encoding="utf-8") as file:
                rows.extend(csv.DictReader(file))
        self.assertEqual(sum(int(r["trials"]) for r in rows if r["method"] == "reg"), 1874)
        with (OUT/"budget.csv").open(encoding="utf-8", newline="") as file:
            self.assertEqual(list(csv.DictReader(file)),
                             [{k: str(v) for k, v in row.items()} for row in summarize_budget(rows)])
