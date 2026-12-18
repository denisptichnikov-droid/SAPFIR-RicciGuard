"""Answer costs from an observed graph. No target IDs, edits or gold enter here."""
from collections import defaultdict

import networkx as nx
import numpy as np

from expansion import cases as c
from sensitivity.queries.extra import TIMES

ROUTES = (*("t"+str(t) for t in TIMES), "adaptive", "flow", "tv16", "jaccard",
          "betweenness", "adamic", "resistance", "popular", "ppr", "peer_ppr")
METHODS = ("subjects", *("route_"+m for m in ROUTES))
IGNORE = float("-inf")


def restart(a, alpha=.85):
    """Row i is Personalized PageRank with restart at i. Isolates stay put."""
    a = a.copy()
    ii = np.flatnonzero(a.sum(1) == 0)
    a[ii,ii] = 1.
    transition = a / a.sum(axis=1, keepdims=True)
    return (1-alpha) * np.linalg.inv(np.eye(len(a)) - alpha*transition)


def resistance(g):
    out = {}
    for block in nx.connected_components(g):
        h = g.subgraph(block)
        nodes = sorted(block)
        pos = {v:i for i,v in enumerate(nodes)}
        a = nx.to_numpy_array(h, nodelist=nodes)
        m = np.linalg.inv(np.diag(a.sum(1)) - a + 1/len(a))
        for u,v in h.edges:
            i,j = pos[u],pos[v]
            out[c.pair(u,v)] = round(float(m[i,i]+m[j,j]-m[i,j]-m[j,i]), 12)
    return out


class Router:
    def __init__(self, observed, graph, raw, time):
        self.facts = observed
        self.graph = graph
        self.nodes = sorted(graph)
        self.pos = {v:i for i,v in enumerate(self.nodes)}
        self.scores = dict(raw)
        self.scores["adaptive"] = raw[f"t{time}"]
        self.ppr = None
        self.peer = {}
        self.subjects = defaultdict(set)
        for u,r,v in observed:
            self.subjects[r,v].add(u)

    def geometry(self):
        if self.ppr is not None:
            return
        self.ppr = restart(nx.to_numpy_array(self.graph, nodelist=self.nodes))
        self.scores["adamic"] = {c.pair(u,v):round(-x,12) for u,v,x in
                                 nx.adamic_adar_index(self.graph,self.graph.edges)}
        self.scores["resistance"] = resistance(self.graph)

    def peer_support(self, relation, v, z):
        """Use other origins of the relation as evidence, dropping it from the walk."""
        if relation not in self.peer:
            rest = c.graph([e for e in self.facts if e[1] != relation])
            rest.add_nodes_from(self.nodes)
            p = restart(nx.to_numpy_array(rest, nodelist=self.nodes))
            labels = defaultdict(set)
            for x,r,y in self.facts:
                if r == relation:
                    labels[x].add(y)
            self.peer[relation] = p,labels
        p,labels = self.peer[relation]
        return sum(p[self.pos[v],self.pos[x]]/len(labels[x])
                   for x in sorted(self.subjects[relation,z] - {v}))

    def prices(self, key, paths):
        """Return a pair of costs for each path in exactly the input order."""
        u, r, s = key
        first = [(len(self.subjects[r,v]), IGNORE) for v,z in paths]
        if len({v for v,z in paths}) > 1:
            return dict.fromkeys(METHODS, first)
        self.geometry()
        prices = {"subjects":first}
        for m in ROUTES:
            costs = []
            for v,z in paths:
                if m == "popular":
                    x,y = IGNORE, -len(self.subjects[s,z])
                elif m == "ppr":
                    x,y = IGNORE, -round(float(self.ppr[self.pos[v],self.pos[z]]),12)
                elif m == "peer_ppr":
                    x,y = IGNORE, -round(float(self.peer_support(s,v,z)),12)
                else:
                    x = self.scores[m][c.pair(u,v)]
                    y = self.scores[m][c.pair(v,z)]
                costs.append((x,y))
            prices["route_"+m] = costs
        return prices
