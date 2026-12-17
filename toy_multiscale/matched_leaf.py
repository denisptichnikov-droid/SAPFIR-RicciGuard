"""Честное сравнение при равном числе частей с нижним уровнем иерархии Microsoft:
многомасштабная хирургия (по возрастанию kappa_t) до того же числа частей, что у листьев
иерархического Leiden (max 10). Также t=1 (обычная кривизна) и t=8, 24."""
import sys, statistics as st, networkx as nx
sys.path.insert(0, "."); sys.argv = sys.argv[:1]
import hier_check as Hc, multiscale as M, compare_ms as C
def run(seed):
    G = M.build(seed)
    pois=[(u,v) for u,v,d in G.edges(data=True) if d["kind"]=="false"]
    br=[(u,v) for u,v,d in G.edges(data=True) if d["kind"]=="bridge"]
    leaf=Hc.hier(G,seed); k=len(leaf)
    res={"MS иерархия, листья":Hc.stats(G,leaf,pois,br)}
    M.TS=(1,8,16,24); K=M.kappa_t(G)
    for t in (1,8,16,24):
        o=sorted(K[t],key=lambda e:(round(K[t][e],7),tuple(sorted(e))))
        res[f"кривизна t={t}, то же число частей"]=Hc.stats(G,C.parts_from_cut(G,o,k),pois,br)
    return res
R=[run(s) for s in range(20)]
for name in R[0]:
    f=[r[name][0] for r in R]; b=[r[name][1] for r in R]; m=[r[name][2] for r in R]; c=[r[name][3] for r in R]
    print(f"{name:36s} ложных внутри {st.mean(f):.2f} (макс {max(f):.2f}) | честных разорвано {st.mean(b):.2f} (макс {max(b):.2f}) | смешанных {st.mean(m):.1f} | частей {st.mean(c):.1f}")
