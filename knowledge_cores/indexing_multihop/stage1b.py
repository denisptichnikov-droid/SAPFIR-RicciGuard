"""Stage 1b: size-aware metrics.
lift      = co-located support pairs / expected under random relabelling with the same group sizes
hop2@B    = given one support, is the other among B-1 extra documents
            (group mates of the known support ranked by query similarity; flat = top by query;
             graph = kNN neighbours ranked by query similarity). Counted in both directions (2*1169).
Also Leiden on edge weights exp(-score) with resolution bisected to the same K.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json, csv
from collections import Counter, defaultdict
from common import *
import ricciguard as rg
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import TruncatedSVD

q, c = data(); n = len(c)
X, _, _ = tfidf_matrix(c); Q = tfidf_matrix(c, [x[2] for x in q])[0]; SIM = Q @ X.T
pos = [tuple(x[3]) for x in q]
ORDER = [{d: r for r, d in enumerate(sorted(range(n), key=lambda d: (-round(SIM[i, d], 12), d)))} for i in range(len(q))]
RANKED = [sorted(o, key=o.get) for o in ORDER]
BUD = (2, 5, 10)

def load_scores(k):
    d = json.loads((OUT/f"scores_k{k}.json").read_text())
    return {m: {tuple(map(int, e.split("-"))): v for e, v in s.items()} for m, s in d["s"].items()}

def lift(lab):
    sizes = Counter(lab); exp = len(pos)*sum(s*(s-1) for s in sizes.values())/(n*(n-1))
    co = sum(lab[a] == lab[b] for a, b in pos)
    return co, exp, co/exp

def hop2(cands_of, B):
    hits = 0
    for i, (a, b) in enumerate(pos):
        for known, other in ((a, b), (b, a)):
            cand = [d for d in cands_of(known, i) if d != known]
            cand.sort(key=ORDER[i].get)
            hits += other in cand[:B-1]
    return hits

def leiden_w(g, score, K, seed=0):
    h = nx.Graph(); h.add_nodes_from(g)
    for (u, v), s in score.items(): h.add_edge(u, v, weight=float(np.exp(-s)))
    lo, hi, best = 0.01, 50., None
    for _ in range(40):
        r = (lo*hi)**.5
        comms = nx.community.leiden_communities(h, resolution=r, seed=seed, weight="weight", theta=0.01, metric="modularity")
        best = (abs(len(comms)-K), r, comms) if best is None or abs(len(comms)-K) < best[0] else best
        if len(comms) == K: break
        lo, hi = (r, hi) if len(comms) < K else (lo, r)
    lab = {v: min(gr) for gr in best[2] for v in gr}
    return [lab[v] for v in range(n)]

def main():
    rows = []
    for B in BUD:
        rows.append(dict(knn=0, K=0, method="flat_tfidf", **{f"hop2@{B}": hop2(lambda kn, i: RANKED[i][:B], B)}))
    flat = {k: v for r in rows for k, v in r.items() if k.startswith("hop2")}
    rows = [dict(knn=0, K=0, method="flat_tfidf", **flat)]
    svd = TruncatedSVD(10, random_state=0).fit_transform(X)
    parts_out = {}
    for k in (5, 10):
        g = knn_graph(X, k); S = load_scores(k)
        rows.append(dict(knn=k, K=0, method="graph_neighbors", **{f"hop2@{B}": hop2(lambda kn, i: list(g[kn]), B) for B in BUD}))
        for res in (0.5, 1., 2., 4.):
            comms = nx.community.leiden_communities(g, resolution=res, seed=0, theta=0.01, metric="modularity", weight=None)
            K = len(comms); lp = {v: min(gr) for gr in comms for v in gr}
            P = {"leiden": [lp[v] for v in range(n)]}
            for m in ("flow", "k1", "k16", "kadapt"):
                P[f"cut_{m}"] = [rg.cut(g, S[m], K)[v] for v in range(n)]
            for m in ("flow", "k16"):
                P[f"leiden_w_{m}"] = leiden_w(g, S[m], K)
            P["kmeans"] = [int(x) for x in KMeans(K, n_init=10, random_state=0).fit_predict(X)]
            P["gmm_svd"] = [int(x) for x in GaussianMixture(K, random_state=0).fit_predict(svd)]
            P["agglo_avg"] = [int(x) for x in AgglomerativeClustering(K, metric="cosine", linkage="average").fit_predict(X)]
            for name, lab in P.items():
                mem = defaultdict(list)
                for v, l in enumerate(lab): mem[l].append(v)
                co, exp, lf = lift(lab)
                r = dict(knn=k, K=K, method=name, groups=len(mem), largest=max(map(len, mem.values())),
                         colocated=int(co), expected=round(exp, 1), lift=round(lf, 2),
                         **{f"hop2@{B}": hop2(lambda kn, i: mem[lab[kn]], B) for B in BUD})
                rows.append(r); parts_out[f"k{k}_K{K}_{name}"] = lab
                print(r, flush=True)
    (OUT/"partitions.json").write_text(json.dumps(parts_out))
    keys = ["knn", "K", "method", "groups", "largest", "colocated", "expected", "lift"] + [f"hop2@{B}" for B in BUD]
    with open(OUT/"stage1b.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print("flat", flat)

if __name__ == "__main__":
    main()
