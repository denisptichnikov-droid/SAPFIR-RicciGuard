"""Многомасштабная хирургия без подгонки числа частей:
(а) режем все рёбра с kappa_t < 0;
(б) порог по возрастанию kappa_t, выбираем отсечку с максимальной модулярностью
    получившихся компонент на исходном графе (как в ricci_community у Ni et al.).
Плюс обычный поток Риччи с тем же правилом (б)."""
import sys, statistics as st, networkx as nx
from networkx.algorithms.community import modularity
sys.path.insert(0, "."); sys.argv = sys.argv[:1]
import toy_check as T, hier_check as Hc, multiscale as M

def comps_after(G, cut):
    H = G.copy(); H.remove_edges_from([tuple(e) for e in cut]); return [set(c) for c in nx.connected_components(H)]

def best_mod(G, order):
    best, bc = -1, None
    for i in range(0, len(order) + 1, 1):
        C = comps_after(G, order[:i])
        q = modularity(G, C)
        if q > best: best, bc = q, C
        if len(C) > 3 * len(G) // 4: break
    return [list(c) for c in bc]

def run(seed, t):
    G = M.build(seed)
    pois = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "false"]
    br = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "bridge"]
    res = {"Leiden верх": Hc.stats(G, Hc.leiden(G, seed), pois, br)}
    M.TS = (t,); K = M.kappa_t(G)[t]
    order = sorted(K, key=lambda e: (round(K[e], 7), tuple(sorted(e))))
    res[f"многомасшт. t={t}, kappa<0"] = Hc.stats(G, [list(c) for c in comps_after(G, [e for e in K if K[e] < 0])], pois, br)
    res[f"многомасшт. t={t}, макс. модулярность"] = Hc.stats(G, best_mod(G, order), pois, br)
    L = T.ricci_lengths(G)
    order = sorted(L, key=lambda e: (-round(L[e], 7), tuple(sorted(e))))
    res["Риччи обычный, макс. модулярность"] = Hc.stats(G, best_mod(G, order), pois, br)
    return res

if __name__ == "__main__":
    t = 16
    R = [run(s, t) for s in range(20)]
    for name in R[0]:
        f=[r[name][0] for r in R]; b=[r[name][1] for r in R]; m=[r[name][2] for r in R]; c=[r[name][3] for r in R]
        print(f"{name:40s} ложных внутри {st.mean(f):.2f} (макс {max(f):.2f}) | честных разорвано {st.mean(b):.2f} (макс {max(b):.2f}) | смешанных {st.mean(m):.1f} | частей {st.mean(c):.1f}")
