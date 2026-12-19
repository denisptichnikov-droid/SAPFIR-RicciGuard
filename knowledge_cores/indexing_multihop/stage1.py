"""Stage 1-2: clustering the whole MultiHop-RAG corpus graph and retrieval through groups.

Partitions at matched numbers of groups K (K taken from Leiden at several resolutions):
graph: Leiden, cut by flow length / kappa_1 / kappa_16 / adaptive kappa_t (single linkage),
       Leiden weighted by flowed metric; graphless: spherical k-means, SVD+GMM (RAPTOR-like),
       average-linkage agglomerative on cosine distance.
Metrics over all 1169 two-document questions: co-location of the two supports,
largest-group share, recall of both supports in a context of B documents.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json, time, csv, argparse
from collections import Counter, defaultdict
from common import *
import ricciguard as rg
from multiscale import multiscale
from scale_choice import choose_time
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import TruncatedSVD

ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, nargs="+", default=[5, 10])
args = ap.parse_args()

q, c = data()
X, vec, idx = tfidf_matrix(c)
Q = tfidf_matrix(c, [x[2] for x in q])[0]
SIM = Q @ X.T
pos = [tuple(x[3]) for x in q]
RANK = [sorted(range(len(c)), key=lambda d: (-round(SIM[i, d], 12), d)) for i in range(len(q))]
BUDGETS = (2, 5, 10, 20)

def scores_for(g, k):
    f = OUT/f"scores_k{k}.json"
    if f.exists():
        d = json.loads(f.read_text())
        return {m: {tuple(map(int, e.split("-"))): v for e, v in s.items()} for m, s in d["s"].items()}, d["t"]
    t0 = time.time(); flow = rg.evolve(g, steps=10)[1]; print(f"  flow {time.time()-t0:.0f}s", flush=True)
    t0 = time.time(); ms = multiscale(g); print(f"  multiscale {time.time()-t0:.0f}s", flush=True)
    t = choose_time(g); print(f"  adaptive t={t}", flush=True)
    s = {"flow": flow, "k1": ms["t1"], "k16": ms["t16"], "kadapt": ms[f"t{t}"]}
    f.write_text(json.dumps({"t": t, "s": {m: {f"{u}-{v}": x for (u, v), x in d.items()} for m, d in s.items()}}))
    return s, t

def as_list(p):  # node -> label
    return [p[v] for v in range(len(c))]

def weighted_leiden(g, lengths, seed):
    h = nx.Graph(); h.add_nodes_from(g)
    for (u, v), l in lengths.items(): h.add_edge(u, v, weight=float(np.exp(-l)))
    comms = nx.community.leiden_communities(h, resolution=1., seed=seed, weight="weight", theta=0.01, metric="modularity")
    return {v: min(gr) for gr in comms for v in gr}

def retrieve(labels, i, B, g=None):
    """Walk the flat ranking; on each new doc add it, then its group mates by query similarity."""
    if labels is None and g is None:
        return set(RANK[i][:B])
    members = defaultdict(list)
    if labels is not None:
        for v, l in enumerate(labels): members[l].append(v)
    ctx, order = [], {d: r for r, d in enumerate(RANK[i])}
    for d in RANK[i]:
        if len(ctx) >= B: break
        if d in ctx: continue
        ctx.append(d)
        mates = members[labels[d]] if labels is not None else list(g[d])
        for m in sorted(mates, key=order.get):
            if len(ctx) >= B: break
            if m not in ctx: ctx.append(m)
    return set(ctx)

def evaluate(name, labels, k, K, g=None):
    row = dict(knn=k, K=K, method=name)
    if labels is not None:
        sizes = Counter(labels)
        row.update(groups=len(sizes), largest=max(sizes.values()),
                   colocated=int(sum(labels[a] == labels[b] for a, b in pos)))
    for B in BUDGETS:
        row[f"recall@{B}"] = sum(set(p) <= retrieve(labels, i, B, g) for i, p in enumerate(pos))
    return row

rows = []
rows.append(evaluate("flat_tfidf", None, 0, 0))
svd = TruncatedSVD(10, random_state=0).fit_transform(X)
for k in args.k:
    g = knn_graph(X, k)
    print(f"k={k} m={g.number_of_edges()} comps={nx.number_connected_components(g)}", flush=True)
    S, t = scores_for(g, k)
    rows.append(evaluate("graph_neighbors", None, k, 0, g))
    for res in (0.5, 1., 2., 4.):
        comms = nx.community.leiden_communities(g, resolution=res, seed=0, theta=0.01, metric="modularity", weight=None)
        lp = {v: min(gr) for gr in comms for v in gr}
        K = len(comms)
        parts = {"leiden": as_list(lp)}
        for m in ("flow", "k1", "k16", "kadapt"):
            try: parts[f"cut_{m}"] = as_list(rg.cut(g, S[m], K))
            except ValueError: pass
        if res == 1.:
            parts["leiden_on_flow"] = as_list(weighted_leiden(g, S["flow"], 0))
        parts["kmeans"] = list(KMeans(K, n_init=10, random_state=0).fit_predict(X))
        parts["gmm_svd"] = list(GaussianMixture(K, random_state=0).fit_predict(svd))
        parts["agglo_avg"] = list(AgglomerativeClustering(K, metric="cosine", linkage="average").fit_predict(X))
        for name, lab in parts.items():
            r = evaluate(name, lab, k, K); r["res"] = res; rows.append(r)
            print({x: r[x] for x in r if x not in ("knn",)}, flush=True)
keys = sorted({x for r in rows for x in r}, key=lambda x: ["knn","res","K","method","groups","largest","colocated"].index(x) if x in ["knn","res","K","method","groups","largest","colocated"] else 99)
with open(OUT/"stage1.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
