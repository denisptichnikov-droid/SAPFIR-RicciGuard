"""Independent small-graph checks for fixed-metric multistep transport."""
import unittest

import networkx as nx
import numpy as np
from scipy.optimize import linprog

import ricciguard as rg
from multiscale import multiscale

STEPS = {"t1": 1, "t4": 4, "t8": 8, "t16": 16, "t24": 24, "nonlazy8": 8}
TOL = 2e-9


def reference_lp(g):
    """Solve the dense coupling LP on each component, including common mass."""
    for component in nx.connected_components(g):
        vertices = sorted(component)
        n = len(vertices)
        if n == 1:
            continue
        index = {v: i for i, v in enumerate(vertices)}
        h = g.subgraph(component)
        distance = dict(nx.all_pairs_shortest_path_length(h))
        cost = [distance[u][v] for u in vertices for v in vertices]
        # Variable i*n+j is mass transported from i to j.
        constraints = np.zeros((2*n, n*n))
        for i in range(n):
            constraints[i, i*n:(i+1)*n] = 1
            constraints[n+i, i::n] = 1
        adjacency = nx.to_numpy_array(h, nodelist=vertices, weight=None)
        walk = adjacency / adjacency.sum(axis=1, keepdims=True)
        lazy = (np.eye(n) + walk) / 2
        for scale, t in STEPS.items():
            probs = np.linalg.matrix_power(walk if scale=="nonlazy8" else lazy, t)
            for u, v in h.edges():
                b = np.concatenate((probs[index[u]], probs[index[v]]))
                result = linprog(cost, A_eq=constraints, b_eq=b, bounds=(0, None),
                                 method="highs", options={"primal_feasibility_tolerance": 1e-10,
                                                           "dual_feasibility_tolerance": 1e-10})
                if not result.success:
                    raise AssertionError(result.message)
                yield scale, tuple(sorted((u, v))), result.fun


class TestMultiscale(unittest.TestCase):
    def test_all_edges_against_independent_lp(self):
        graphs = [
            nx.balanced_tree(2, 2),
            nx.cycle_graph(6),
            nx.cycle_graph(5),
            nx.Graph([(7, 0), (0, 8), (8, 7), (0, 3), (3, 5), (5, 6), (6, 8), (3, 11)]),
            nx.disjoint_union_all([nx.empty_graph(2), nx.path_graph(2),
                                   nx.star_graph(4), nx.complete_graph(3)]),
        ]
        for number, g in enumerate(graphs):
            result = multiscale(g)
            edges = {tuple(sorted(e)) for e in g.edges()}
            self.assertEqual(set(result), set(STEPS))
            for scores in result.values():
                self.assertEqual(set(scores), edges)
            for scale, edge, expected in reference_lp(g):
                with self.subTest(graph=number, scale=scale, edge=edge):
                    self.assertAlmostEqual(result[scale][edge], expected, delta=TOL)

    def test_t1_is_one_minus_initial_curvature(self):
        g = nx.disjoint_union_all([nx.barbell_graph(4, 2), nx.path_graph(2), nx.empty_graph(1)])
        initial = rg.evolve(g, steps=1)[0]
        distances = multiscale(g)["t1"]
        self.assertEqual(set(distances), set(initial))
        for edge, kappa in initial.items():
            self.assertAlmostEqual(distances[edge], 1-kappa, delta=TOL)

    def test_nonlazy_bipartite_parity_and_pair(self):
        # The endpoints start in opposite parts, so the two non-lazy measures
        # stay on disjoint parts with transport cost at least one.
        for g in (nx.path_graph(7), nx.complete_bipartite_graph(2, 4), nx.cycle_graph(6)):
            values = multiscale(g)
            self.assertTrue(all(x >= 1-TOL for x in values["nonlazy8"].values()))
        pair = multiscale(nx.path_graph(2))
        for scale in STEPS:
            expected = 1 if scale=="nonlazy8" else 0
            self.assertAlmostEqual(pair[scale][0, 1], expected, delta=TOL)

    def test_triangle_closed_form(self):
        # Off the constant vector, P on K3 has eigenvalue -1/2, lazy P has 1/4.
        scores = multiscale(nx.complete_graph(3))
        for scale, t in STEPS.items():
            expected = (0.5 if scale=="nonlazy8" else 0.25)**t
            for value in scores[scale].values():
                self.assertAlmostEqual(value, expected, delta=TOL)

    def test_permutation_with_isolate_and_nonconsecutive_ids(self):
        g = nx.barbell_graph(3, 2)
        g.add_node(8)
        rename = dict(enumerate([102, -7, 81, -20, 33, 5, 98, 0, 1]))
        h = nx.Graph()
        h.add_nodes_from(reversed(list(rename.values())))
        h.add_edges_from((rename[v], rename[u]) for u, v in reversed(list(g.edges())))
        left, right = multiscale(g), multiscale(h)
        for scale in STEPS:
            for (u, v), value in left[scale].items():
                e = tuple(sorted((rename[u], rename[v])))
                self.assertAlmostEqual(right[scale][e], value, delta=TOL)

    def test_no_edges(self):
        for n in (0, 1, 5):
            self.assertEqual(multiscale(nx.empty_graph(n)), {k: {} for k in STEPS})


if __name__=="__main__":
    unittest.main()
