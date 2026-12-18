"""Regression checks for the graph-count, insertion and walk-scale tests."""
import unittest

import networkx as nx
import numpy as np

from multiscale import multiscale
from sensitivity.queries.evaluate import OUT, fixed_count
from sensitivity.queries.extra import subset
from sensitivity.queries.methods import resistance, restart
from sensitivity.queries import summarize as sq, long, stress
from sensitivity.insertions import summarize as ins
from sensitivity.docs import experiment as docs


class SensitivityTests(unittest.TestCase):
    def test_exact_quotas(self):
        # One sure decision, half the tied boundary and no guesses at k=2.
        trials = [(3,1.),(2,0.),(2,1.),(0,.5)]
        self.assertEqual(fixed_count(trials,2),(1.5,0))
        self.assertEqual(fixed_count(list(reversed(trials)),4),(2.5,1))

    def test_transport_components(self):
        g=nx.disjoint_union(nx.cycle_graph(4),nx.path_graph(5))
        edges=[(0,1),(4,5),(5,6)]
        full=multiscale(g)
        for t,values in subset(g,edges,(1,4,16)).items():
            for e in edges:
                self.assertAlmostEqual(values[e],full["t"+str(t)][e],places=9)

    def test_electrical_distance(self):
        g=nx.disjoint_union(nx.path_graph(3),nx.complete_graph(3))
        d=resistance(g)
        self.assertAlmostEqual(d[0,1],1.)
        self.assertAlmostEqual(d[3,4],2/3)

    def test_pagerank(self):
        g=nx.path_graph(4)
        g.add_node(4)
        a=nx.to_numpy_array(g)
        p=restart(a)
        self.assertTrue(np.allclose(p.sum(axis=1),1.))
        x=nx.pagerank(g,alpha=.85,personalization={0:1},tol=1e-12,max_iter=1000)
        self.assertTrue(np.allclose(p[0],[x[i] for i in range(5)]))
        self.assertEqual(p[4,4],1.)

    def test_crossed_controls(self):
        rows=long.read(OUT/"runs.csv")
        self.assertEqual(len(rows),3528)
        self.assertEqual(sq.check_previous(rows),1848)
        for r in rows:
            self.assertLessEqual(int(r["joint"]),int(r["correct"]))
            if r["mode"]=="swap" and r["method"] in sq.METHODS:
                self.assertEqual(r["correct"],r["wrong"])

    def test_composition(self):
        rows=long.read(OUT/"subsets.csv")
        self.assertEqual(len(rows),127)
        self.assertEqual(len({r["graphs"] for r in rows}),127)
        for r in rows:
            self.assertEqual(len(r["graphs"].split("|")),int(r["k"]))

    def test_long_times(self):
        x=long.read(OUT/"long_runs.csv")
        self.assertEqual(len(x),616)
        rebuilt=list(long.summary(x,long.read(OUT/"runs.csv")))
        for old,new in zip(long.read(OUT/"long.csv"),rebuilt,strict=True):
            self.assertEqual(old["group"],new["group"])
            for name in ("u1","post","second_acc_at_half","u1_tol_1e8"):
                self.assertAlmostEqual(float(old[name]),new[name],places=5)

        stress_rows=list(stress.aggregate(long.read(OUT/"stress_runs.csv")))
        for old,new in zip(long.read(OUT/"stress.csv"),stress_rows,strict=True):
            self.assertEqual(old["method"],new["method"])
            self.assertAlmostEqual(float(old["delta_96_minus_method"]),new["delta_96_minus_method"],places=5)

    def test_budgets(self):
        rows=list(ins.expand(ins.read(ins.HERE/"runs.csv")))
        self.assertEqual(ins.check12(rows),784)
        self.assertEqual(len(rows),5616)
        for r in rows:
            ins.vector(r)
            if r["panel"] in ("f1db","openflights"):
                self.assertLessEqual(int(r["goals"]),16 if r["panel"]=="f1db" else 20)

    def test_document_grids(self):
        panels=docs.load()
        self.assertEqual(len(panels),220)
        self.assertEqual(sum(p["hit"] for p in panels),146)
        for p in panels:
            ordered=[divmod(e,10) for e in p["rank"]]
            self.assertNotIn(tuple(p["add"]),ordered[:max(docs.DENSITIES)])
        for k,r in enumerate(docs.evaluate(panels[0])):
            self.assertLessEqual(r["joint"],min(r["separated"],r["post"]))
        self.assertEqual(k+1,len(docs.DENSITIES)*len(docs.METHODS))


if __name__=="__main__":
    unittest.main()
