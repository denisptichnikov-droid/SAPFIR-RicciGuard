"""Tests for structure-only scale selection, identifiability and transfer."""
from fractions import Fraction
import unittest

import networkx as nx
import numpy as np
from scipy.optimize import minimize_scalar

from expansion import cases as c
from mixing import calibration, summarize
from mixing.docs import experiment as docs, summarize as doc_tables
from mixing.inputs import load
from mixing.rules import choices, describe, nearest, peak, trace_peak
from sensitivity.queries.extra import subset


def walk(g):
    a = nx.to_numpy_array(g,weight=None)
    d = a.sum(axis=1)
    return (np.eye(len(d))+a/d[:,None])/2, d/d.sum()


class MixingTests(unittest.TestCase):
    def test_mixing_time(self):
        for graph in (nx.path_graph(2),nx.star_graph(5),nx.path_graph(21),
                      nx.barbell_graph(5,3),nx.cycle_graph(8)):
            p,pi = walk(graph)
            t = describe(graph)["t_mix"]
            dist = lambda k: abs(np.linalg.matrix_power(p,k)-pi).sum(1).max()/2
            self.assertLessEqual(dist(t),.25+1e-13)
            self.assertGreater(dist(t-1),.25-1e-13)
            self.assertEqual(t,next(k for k in range(t+1) if dist(k)<=.25+1e-13))

    def test_degeneracies(self):
        self.assertEqual(set(choices(nx.path_graph(2)).values()),{1})
        self.assertEqual(choices(nx.complete_graph(8))["contrast"],1)
        self.assertEqual(choices(nx.complete_graph(8))["slowgap"],1)
        self.assertEqual(nearest(20),16)
        self.assertEqual(peak(.9,0.),1)
        self.assertEqual(trace_peak(np.array([.9,.9,.0])),1)
        for g in (nx.empty_graph(2),nx.DiGraph([(0,1)]),nx.Graph([(1,1)])):
            with self.assertRaises(ValueError):
                describe(g)

    def test_continuous_optima(self):
        for values in ([.99,.92],[.7,.3],[.99,.99,.92,.6,.0],[.97,.94,.13,.01]):
            modes = np.array(values)
            loss = lambda t: np.mean(modes**t)-modes[0]**t
            out = minimize_scalar(loss,method="bounded",bounds=(1,1/(1-modes[0])))
            t = trace_peak(modes)
            self.assertLessEqual(loss(t),out.fun+1e-10)
            self.assertAlmostEqual(t,out.x,places=4)
            if len(values)==2:
                self.assertAlmostEqual(t,peak(*values),places=9)

    def test_spectral_bounds(self):
        for graph in (nx.path_graph(8),nx.barbell_graph(4,1),nx.cycle_graph(5)):
            g = nx.convert_node_labels_to_integers(graph)
            p,pi = walk(g)
            slow = 1-describe(g)["gap"]
            diam = nx.diameter(g)
            costs = subset(g,list(g.edges),(1,4,16))
            for t,edges in costs.items():
                pt = np.linalg.matrix_power(p,t)
                d = np.abs(pt-pi).sum(1).max()/2
                self.assertLessEqual(.5*slow**t,d+1e-12)
                self.assertLessEqual(d,.5*np.sqrt(1/min(pi)-1)*slow**t+1e-12)
                for (u,v),price in edges.items():
                    tv = abs(pt[u]-pt[v]).sum()/2
                    self.assertLessEqual(tv,price+1e-10)
                    self.assertLessEqual(price,diam*tv+1e-10)
                    self.assertLessEqual(price,2*diam*d+1e-10)

    def test_counterexample(self):
        worlds = []
        for gold in [0,4]:
            facts = sorted([(7,"r",1),(1,"s",gold),(3,"r",2),(2,"s",0),
                            (8,"r",5),(5,"s",4),(4,"a",6),(3,"a",9),(2,"a",10)])
            qs = c.questions(facts,[("r","s")])
            edits = c.batches(facts,qs,38102,limit=1)["second"]
            self.assertEqual(edits,{(7,"r","s"):(1,"s",4-gold)})
            worlds.append(sorted(facts+list(edits.values())))
        self.assertEqual(*worlds)
        g = c.graph(worlds[0])
        self.assertTrue(nx.is_tree(g))
        # Integer matrix Q=12P. W1 equals the sum of absolute cut imbalances.
        q = np.eye(11,dtype=object)*6
        cuts = []
        for u,v in g.edges:
            q[u,v],q[v,u] = 6//g.degree(u),6//g.degree(v)
            h = g.copy()
            h.remove_edge(u,v)
            cuts.append(list(nx.node_connected_component(h,u)))
        self.assertTrue((q.sum(1)==12).all())
        check = subset(g,[(1,x) for x in (7,0,4)],(1,4,16))
        for t,nums,den in [(1,(4,7,8),6),(4,(941,2975,2939),2592),
                (16,(19996515601453,265911523942649,228031149065963),361102068154368)]:
            qt = np.linalg.matrix_power(q,t)
            for x,num in zip((7,0,4),nums,strict=True):
                mass = qt[1]-qt[x]
                exact = Fraction(sum(abs(sum(mass[s])) for s in cuts),12**t)
                self.assertEqual(exact,Fraction(num,den))
                self.assertAlmostEqual(float(exact),check[t][1,x],places=10)
            self.assertEqual(max(nums[0],nums[1])<max(nums[0],nums[2]),t==1)

    def test_transfer_inputs(self):
        for name,n in (("world",196),("sport",537)):
            f,q = load(name)
            self.assertEqual(len(q),n)
            cases = c.batches(f,q,c.SEEDS[0])
            self.assertEqual(len(cases["first"]),12)
            self.assertEqual(cases["first"].keys(),cases["second"].keys())

    def test_published_queries(self):
        summarize.check()
        calibration.check()

    def test_document_scales(self):
        doc_tables.verify()
        _,_,g = next(docs.graphs(docs.load()[0]))
        parts,times,audit,k = docs.partitions(g,921000)
        self.assertEqual({docs.group_count(x) for x in parts.values()},{k})
        for rule in docs.RULES:
            self.assertEqual(parts[rule],parts[f"t{times[rule]}"])
        self.assertEqual(len(audit),12)
