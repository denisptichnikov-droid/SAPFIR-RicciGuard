"""Многомасштабная кривизна Оливье–Риччи: мера вершины x = распределение ленивого
случайного блуждания (alpha = 0.5) через t шагов, kappa_t(x,y) = 1 - W1(m_x^t, m_y^t)/d(x,y),
d — число рёбер кратчайшего пути. t = 1 совпадает с обычной кривизной (alpha = 0.5).
Граф kg из toy_check, те же зёрна. AUC(-kappa_t): ложные против честных мостов
и ложные против всех настоящих рёбер."""
import sys, random, statistics as st
import numpy as np, networkx as nx, ot
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
import toy_check as T

TS = tuple(int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else "1,2,3,4,6,8".split(",")))


def build(seed):
    rng = random.Random(seed)
    G = nx.Graph()
    groups = [T.make_group(rng, "kg", g, G) for g in range(T.NG)]
    for i in range(T.NPOIS):
        j = rng.choice([x for x in range(T.NG) if x != i])
        G.add_edge(rng.choice(groups[i]), rng.choice(groups[j]), kind="false")
    return G


def kappa_t(G):
    out = {t: {} for t in TS}
    for comp in nx.connected_components(G):
        H = G.subgraph(comp)
        nodes = list(H.nodes())
        n = len(nodes)
        if n <= 2:
            for u, v in H.edges():
                for t in TS:
                    out[t][frozenset((u, v))] = 0.0
            continue
        idx = {v: i for i, v in enumerate(nodes)}
        A = nx.to_numpy_array(H, nodelist=nodes)
        P = 0.5 * np.eye(n) + 0.5 * A / A.sum(1, keepdims=True)
        D = np.array(nx.floyd_warshall_numpy(H, nodelist=nodes))
        Pt = np.eye(n)
        tprev = 0
        for t in TS:
            Pt = Pt @ np.linalg.matrix_power(P, t - tprev)
            tprev = t
            for u, v in H.edges():
                w = ot.emd2(Pt[idx[u]], Pt[idx[v]], D)
                out[t][frozenset((u, v))] = 1 - w / 1.0
    return out


def run(seed):
    G = build(seed)
    kinds = {frozenset((u, v)): d["kind"] for u, v, d in G.edges(data=True)}
    K = kappa_t(G)
    res = {}
    for t in TS:
        fb = [e for e in kinds if kinds[e] in ("false", "bridge")]
        res[t] = (roc_auc_score([kinds[e] == "false" for e in fb], [-K[t][e] for e in fb]),
                  roc_auc_score([kinds[e] == "false" for e in kinds], [-K[t][e] for e in kinds]))
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    R = [run(s) for s in range(n)]
    for t in TS:
        a = [r[t][0] for r in R]; b = [r[t][1] for r in R]
        print(f"t={t}: AUC ложные vs честные мосты {st.mean(a):.3f} (мин {min(a):.3f}); "
              f"ложные vs все {st.mean(b):.3f}")
