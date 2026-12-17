"""Сравнение разбиений на графе kg (те же зёрна, что в toy_check):
  Leiden верхний уровень, иерархический Leiden (max 10, как в MS GraphRAG),
  обычный поток Риччи с хирургией (toy_check.ricci_lengths),
  многомасштабная хирургия: режем рёбра по возрастанию kappa_t до числа частей Leiden.
Метрики: доля ложных рёбер внутри одной части, доля разорванных честных мостов,
число частей, смешивающих разные вопросы."""
import sys, random, statistics as st
import networkx as nx
sys.path.insert(0, ".")
sys.argv = sys.argv[:2]
import toy_check as T
import hier_check as Hc
import multiscale as M

TMS = int(sys.argv[1]) if False else 16


def parts_from_cut(G, order, k):
    H = G.copy()
    for e in order:
        if nx.number_connected_components(H) >= k:
            break
        u, v = tuple(e)
        H.remove_edge(u, v)
    return [list(c) for c in nx.connected_components(H)]


def run(seed):
    G = M.build(seed)
    pois = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "false"]
    br = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "bridge"]
    top = Hc.leiden(G, seed)
    k = len(top)
    res = {"Leiden верх": Hc.stats(G, top, pois, br),
           "Leiden иерархия (листья)": Hc.stats(G, Hc.hier(G, seed), pois, br)}
    L = T.ricci_lengths(G)
    order = sorted(L, key=lambda e: (-round(L[e], 7), tuple(sorted(e))))
    res["Риччи обычный"] = Hc.stats(G, parts_from_cut(G, order, k), pois, br)
    M.TS = (TMS,)
    K = M.kappa_t(G)[TMS]
    order = sorted(K, key=lambda e: (round(K[e], 7), tuple(sorted(e))))
    res[f"Риччи многомасштабный t={TMS}"] = Hc.stats(G, parts_from_cut(G, order, k), pois, br)
    return res


if __name__ == "__main__":
    n = 20
    R = [run(s) for s in range(n)]
    for name in R[0]:
        f = [r[name][0] for r in R]; b = [r[name][1] for r in R]; m = [r[name][2] for r in R]; c = [r[name][3] for r in R]
        print(f"{name:32s} ложных внутри {st.mean(f):.2f} (макс {max(f):.2f}) | честных мостов разорвано "
              f"{st.mean(b):.2f} (макс {max(b):.2f}) | смешанных {st.mean(m):.1f} | частей {st.mean(c):.1f}")
