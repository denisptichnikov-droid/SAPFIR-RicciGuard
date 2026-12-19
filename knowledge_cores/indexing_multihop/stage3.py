"""Stage 3: re-indexing stability when p% of documents are added.

Old index: kNN graph (k=5) without a random held-out set H; new index: graph of all documents.
TF-IDF vectors are fitted on the whole corpus so only the graph changes.
For each method we count groups of the new partition whose summary must be regenerated:
  stale  = a new group whose set of OLD documents differs from every old group (pure reshuffle),
  touched= a new group that is stale or received new documents;
and the share of documents lying in such groups (proxy for summary tokens).
Also: curvature locality - change of flowed length vs hop distance to the nearest added document.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import csv, json, time
from collections import defaultdict
from common import *
import ricciguard as rg
import igraph as ig, leidenalg as la

q, c = data(); n = len(c)
X, _, _ = tfidf_matrix(c)
K_NN = 5

def knn_sub(nodes):
    nodes = sorted(nodes); Xs = X[nodes]; S = Xs @ Xs.T; np.fill_diagonal(S, -np.inf)
    g = nx.Graph(); g.add_nodes_from(nodes)
    for a, i in enumerate(nodes):
        order = sorted(range(len(nodes)), key=lambda j: (-round(S[a, j], 12), nodes[j]))[:K_NN]
        g.add_edges_from((i, nodes[j]) for j in order)
    return g

def la_leiden(g, weights=None, init=None, seed=0, res=1.):
    nodes = sorted(g); idx = {v: i for i, v in enumerate(nodes)}
    h = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in g.edges])
    w = [weights[(min(u, v), max(u, v))] for u, v in g.edges] if weights else None
    memb = None
    if init is not None:  # warm start: old labels, new documents as singletons
        lab = {}; memb = []
        for v in nodes:
            key = init.get(v, ("new", v)); memb.append(lab.setdefault(key, len(lab)))
    p = la.find_partition(h, la.RBConfigurationVertexPartition, weights=w, initial_membership=memb,
                          resolution_parameter=res, seed=seed, n_iterations=-1)
    return {v: p.membership[idx[v]] for v in nodes}

def match_res(g, w, K, seed):
    lo, hi = 0.01, 20.
    for _ in range(40):
        r = (lo*hi)**.5; k = len(set(la_leiden(g, w, seed=seed, res=r).values()))
        if k == K: return r
        lo, hi = (r, hi) if k < K else (lo, r)
    return r

def groups(p):
    d = defaultdict(set)
    for v, l in p.items(): d[l].add(v)
    return list(d.values())

def churn(old, new, added):
    oldsets = {frozenset(s) for s in groups(old)}
    stale = touched = docs = 0; G = groups(new)
    for s in G:
        olds = frozenset(s - added)
        st = bool(olds) and olds not in oldsets
        tc = st or bool(s & added)
        stale += st; touched += tc; docs += len(s) if tc else 0
    return dict(groups=len(G), stale=stale, touched=touched, touched_docs=docs,
                stale_pct=round(100*stale/len(G), 1), touched_pct=round(100*touched/len(G), 1),
                docs_pct=round(100*docs/n, 1))

def wts(flow): return {e: float(np.exp(-l)) for e, l in flow.items()}

rows, loc = [], []
rng = np.random.default_rng(2026)
for p in (1, 5, 10):
    for rep in range(5):
        H = set(rng.choice(n, size=max(1, round(n*p/100)), replace=False).tolist())
        g0 = knn_sub(set(range(n)) - H); g1 = knn_sub(range(n))
        t = time.time(); f0 = rg.evolve(g0, 10)[1]; f1 = rg.evolve(g1, 10)[1]; tf = time.time()-t
        # resolution for la_leiden ~ same as modularity resolution 1
        P = {}
        o = la_leiden(g0, seed=rep); P["leiden_fresh"] = (o, la_leiden(g1, seed=rep))
        P["leiden_fresh_newseed"] = (o, la_leiden(g1, seed=rep+100))
        P["leiden_warm"] = (o, la_leiden(g1, init=o, seed=rep))
        K0 = len(groups(o)); K1 = len(groups(P["leiden_fresh"][1]))
        r = match_res(g0, wts(f0), K0, rep)   # same number of groups as plain Leiden on the old graph
        ow = la_leiden(g0, wts(f0), seed=rep, res=r)
        P["ricci_leiden_fresh"] = (ow, la_leiden(g1, wts(f1), seed=rep, res=r))
        P["ricci_leiden_warm"] = (ow, la_leiden(g1, wts(f1), init=ow, seed=rep, res=r))
        P["flow_cut"] = (rg.cut(g0, f0, K0), rg.cut(g1, f1, K1))
        for name, (a, b) in P.items():
            r = dict(pct=p, rep=rep, method=name, added=len(H), old_groups=len(groups(a)), **churn(a, b, H))
            rows.append(r); print(r, flush=True)
        # locality of the flow: relative change of normalised length vs distance to added docs
        dist = nx.multi_source_dijkstra_path_length(g1, H)
        for e, l in f0.items():
            if e in f1:
                d = min(dist.get(e[0], 99), dist.get(e[1], 99))
                loc.append(dict(pct=p, rep=rep, hops=d, rel=abs(f1[e]-l)/l))
        print(f"p={p} rep={rep} flow pair {tf:.0f}s", flush=True)
for f, R in (("stage3.csv", rows), ("stage3_locality.csv", loc)):
    with open(OUT/f, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(R[0])); w.writeheader(); w.writerows(R)
