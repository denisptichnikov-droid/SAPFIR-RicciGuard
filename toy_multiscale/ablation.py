"""Абляция RicciGuard: убираем по одному элементу, сравниваем при одинаковом числе
частей с листьями иерархического Leiden (max 10).
  полный      — ленивое блуждание alpha=0.5, t=16, W1 по кратчайшим путям;
  без масштаба — t=1 (классическая кривизна);
  без лени     — alpha=0 (простое блуждание), t=16;
  без транспорта — вместо W1 полная вариация 0.5*||m_x - m_y||_1, t=16;
  без кривизны — порядок разреза по посредничеству рёбер (Girvan–Newman, один расчёт);
  случайный порядок разреза.
Метрики: AUC ложный vs честный мост (где есть оценка), доля ложных внутри частей,
доля разорванных честных мостов."""
import sys, random, statistics as st
import numpy as np, networkx as nx, ot
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "."); sys.argv = sys.argv[:1]
import hier_check as Hc, multiscale as M, compare_ms as C


def scores(G, t, alpha, dist):
    S = {}
    for comp in nx.connected_components(G):
        H = G.subgraph(comp); nodes = list(H.nodes()); n = len(nodes)
        if n <= 2:
            for u, v in H.edges(): S[frozenset((u, v))] = 0.0
            continue
        idx = {v: i for i, v in enumerate(nodes)}
        A = nx.to_numpy_array(H, nodelist=nodes)
        P = alpha * np.eye(n) + (1 - alpha) * A / A.sum(1, keepdims=True)
        Pt = np.linalg.matrix_power(P, t)
        D = np.array(nx.floyd_warshall_numpy(H, nodelist=nodes))
        for u, v in H.edges():
            a, b = Pt[idx[u]], Pt[idx[v]]
            w = ot.emd2(a, b, D) if dist == "w1" else 0.5 * np.abs(a - b).sum()
            S[frozenset((u, v))] = 1 - w  # «кривизна»: меньше — подозрительнее
    return S


def run(seed):
    G = M.build(seed)
    kinds = {frozenset((u, v)): d["kind"] for u, v, d in G.edges(data=True)}
    pois = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "false"]
    br = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "bridge"]
    k = len(Hc.hier(G, seed))
    fb = [e for e in kinds if kinds[e] in ("false", "bridge")]
    out = {}
    variants = {"полный (t=16, alpha=0.5, W1)": (16, 0.5, "w1"),
                "без масштаба (t=1)": (1, 0.5, "w1"),
                "без лени (alpha=0)": (16, 0.0, "w1"),
                "без транспорта (TV вместо W1)": (16, 0.5, "tv")}
    for name, (t, a, d) in variants.items():
        S = scores(G, t, a, d)
        auc = roc_auc_score([kinds[e] == "false" for e in fb], [-S[e] for e in fb])
        order = sorted(S, key=lambda e: (round(S[e], 7), tuple(sorted(e))))
        f, b, _, _ = Hc.stats(G, C.parts_from_cut(G, order, k), pois, br)
        out[name] = (auc, f, b)
    eb = nx.edge_betweenness_centrality(G)
    ebs = {frozenset(e): v for e, v in eb.items()}
    auc = roc_auc_score([kinds[e] == "false" for e in fb], [ebs[e] for e in fb])
    order = sorted(ebs, key=lambda e: (-ebs[e], tuple(sorted(e))))
    f, b, _, _ = Hc.stats(G, C.parts_from_cut(G, order, k), pois, br)
    out["без кривизны (посредничество рёбер)"] = (auc, f, b)
    rng = random.Random(seed); order = list(kinds); rng.shuffle(order)
    f, b, _, _ = Hc.stats(G, C.parts_from_cut(G, order, k), pois, br)
    out["случайный порядок"] = (0.5, f, b)
    f, b, _, _ = Hc.stats(G, Hc.hier(G, seed), pois, br)
    out["иерархический Leiden (как MS)"] = (float("nan"), f, b)
    return out


if __name__ == "__main__":
    R = [run(s) for s in range(20)]
    for name in R[0]:
        a = [r[name][0] for r in R if r[name][0] == r[name][0]]
        f = [r[name][1] for r in R]; b = [r[name][2] for r in R]
        astr = f"{st.mean(a):.2f}" if a else " -- "
        print(f"{name:38s} AUC {astr} | ложных внутри {st.mean(f):.2f} | честных разорвано {st.mean(b):.2f}")
