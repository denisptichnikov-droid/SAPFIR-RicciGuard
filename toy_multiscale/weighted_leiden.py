"""Leiden с весами из многомасштабной кривизны: w = exp(beta * kappa_t).
Сравнение с обычным Leiden (верхний уровень) и с весами из обычной кривизны (t=1)."""
import sys, statistics as st, math, networkx as nx, igraph as ig, leidenalg
sys.path.insert(0, "."); sys.argv = sys.argv[:1]
import hier_check as Hc, multiscale as M

def wleiden(G, W, seed):
    nodes = list(G.nodes()); idx = {v: i for i, v in enumerate(nodes)}
    E = list(G.edges())
    h = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in E])
    h.es["weight"] = [W[frozenset(e)] for e in E]
    part = leidenalg.find_partition(h, leidenalg.ModularityVertexPartition, weights="weight", seed=seed)
    return [[nodes[m] for m in c] for c in part]

def run(seed):
    G = M.build(seed)
    pois = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "false"]
    br = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "bridge"]
    res = {"Leiden": Hc.stats(G, Hc.leiden(G, seed), pois, br)}
    M.TS = (1, 16); K = M.kappa_t(G)
    for t in (1, 16):
        for beta in (2, 4, 8):
            W = {e: math.exp(beta * K[t][e]) for e in K[t]}
            res[f"Leiden+Риччи t={t} beta={beta}"] = Hc.stats(G, wleiden(G, W, seed), pois, br)
    return res

R = [run(s) for s in range(20)]
for name in R[0]:
    f=[r[name][0] for r in R]; b=[r[name][1] for r in R]; m=[r[name][2] for r in R]; c=[r[name][3] for r in R]
    print(f"{name:28s} ложных внутри {st.mean(f):.2f} (макс {max(f):.2f}) | честных разорвано {st.mean(b):.2f} (макс {max(b):.2f}) | смешанных {st.mean(m):.1f} | частей {st.mean(c):.1f}")
