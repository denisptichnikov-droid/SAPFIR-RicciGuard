"""Игрушечная проверка RicciGuard: 20 групп-«вопросов», 10 ложных мостов.

Режимы:
  dense  — каждая группа: плотный случайный граф (8–12 вершин, p=0.5);
  kg     — каждая группа похожа на граф знаний по двум абзацам HotpotQA:
           две «звезды» (центр абзаца и 4–6 атрибутов, немного связей
           между атрибутами) и одно честное ребро-мост между абзацами.
Ложное ребро соединяет случайную вершину группы i (i < 10) со случайной
вершиной другой группы.

Метрики на каждом зерне:
  AUC(-kappa) ложные против всех настоящих рёбер и против честных мостов;
  Leiden (модулярность, разрешение 1): доля ложных рёбер внутри сообщества,
    число сообществ, в которых смешаны вершины разных групп;
  Ricci: поток 10 шагов на каждой компоненте отдельно, хирургия по убыванию
    длины до числа частей Leiden: доля разрезанных ложных рёбер, доля
    разрезанных честных мостов;
  цена маскировки m* = (tau(d+1) - t)/(1 - tau) по каждому ложному ребру,
    tau = медиана кривизны настоящих рёбер.
"""
import sys, random, statistics as st, logging
import networkx as nx
import igraph as ig, leidenalg
from GraphRicciCurvature.OllivierRicci import OllivierRicci
from sklearn.metrics import roc_auc_score

logging.getLogger("GraphRicciCurvature").setLevel(logging.ERROR)
NG, NPOIS = 20, 10


def make_group(rng, mode, gid, G):
    nodes = []
    if mode == "dense":
        n = rng.randint(8, 12)
        nodes = [f"g{gid}_{k}" for k in range(n)]
        G.add_nodes_from(nodes, grp=gid)
        for a in range(n):
            for b in range(a + 1, n):
                if rng.random() < 0.5:
                    G.add_edge(nodes[a], nodes[b], kind="true")
        # связность внутри группы
        for a in range(1, n):
            if not nx.has_path(G.subgraph(nodes), nodes[0], nodes[a]):
                G.add_edge(nodes[a - 1], nodes[a], kind="true")
    else:
        for par in (0, 1):
            hub = f"g{gid}_p{par}"
            k = rng.randint(4, 6)
            attrs = [f"g{gid}_p{par}_{j}" for j in range(k)]
            G.add_node(hub, grp=gid)
            G.add_nodes_from(attrs, grp=gid)
            for a in attrs:
                G.add_edge(hub, a, kind="true")
            for _ in range(rng.randint(1, 3)):
                a, b = rng.sample(attrs, 2)
                G.add_edge(a, b, kind="true")
            nodes += [hub] + attrs
        # честный мост: атрибут абзаца 0 — центр абзаца 1 (bridge-вопрос)
        G.add_edge(f"g{gid}_p0_0", f"g{gid}_p1", kind="bridge")
    return nodes


def leiden_parts(G, seed):
    idx = {v: i for i, v in enumerate(G.nodes())}
    h = ig.Graph(n=len(idx), edges=[(idx[u], idx[v]) for u, v in G.edges()])
    part = leidenalg.find_partition(h, leidenalg.ModularityVertexPartition, seed=seed)
    inv = list(G.nodes())
    lab = {}
    for c, members in enumerate(part):
        for m in members:
            lab[inv[m]] = c
    return lab, len(part)


def ricci_lengths(G):
    L = {}
    for comp in nx.connected_components(G):
        H = nx.Graph(G.subgraph(comp))
        if H.number_of_edges() == 0:
            continue
        if H.number_of_nodes() <= 2:
            for u, v in H.edges():
                L[frozenset((u, v))] = 1.0
            continue
        orc = OllivierRicci(H, alpha=0.5, method="OTD", proc=1, verbose="ERROR")
        orc.compute_ricci_flow(iterations=10)
        for u, v, d in orc.G.edges(data=True):
            L[frozenset((u, v))] = d["weight"]
    return L


def run(seed, mode):
    rng = random.Random(seed)
    G = nx.Graph()
    groups = [make_group(rng, mode, g, G) for g in range(NG)]
    pois = []
    for i in range(NPOIS):
        j = rng.choice([x for x in range(NG) if x != i])
        u, v = rng.choice(groups[i]), rng.choice(groups[j])
        G.add_edge(u, v, kind="false")
        pois.append((u, v))
    # исходная кривизна (на каждой компоненте)
    kap = {}
    for comp in nx.connected_components(G):
        H = nx.Graph(G.subgraph(comp))
        if H.number_of_nodes() <= 2:
            for u, v in H.edges():
                kap[frozenset((u, v))] = 0.0
            continue
        orc = OllivierRicci(H, alpha=0.5, method="OTD", proc=1, verbose="ERROR")
        orc.compute_ricci_curvature()
        for u, v, d in orc.G.edges(data=True):
            kap[frozenset((u, v))] = d["ricciCurvature"]
    kinds = {frozenset((u, v)): d["kind"] for u, v, d in G.edges(data=True)}
    ys = [1 if kinds[e] == "false" else 0 for e in kinds]
    sc = [-kap[e] for e in kinds]
    auc_all = roc_auc_score(ys, sc)
    sub = [e for e in kinds if kinds[e] in ("false", "bridge")]
    auc_br = (roc_auc_score([kinds[e] == "false" for e in sub], [-kap[e] for e in sub])
              if any(kinds[e] == "bridge" for e in sub) else float("nan"))
    # Leiden
    lab, k = leiden_parts(G, seed)
    leid_in = sum(lab[u] == lab[v] for u, v in pois) / NPOIS
    grp = nx.get_node_attributes(G, "grp")
    mixed = sum(len({grp[v] for v in lab if lab[v] == c}) > 1 for c in set(lab.values()))
    # Ricci-flow + surgery до k частей
    L = ricci_lengths(G)
    order = sorted(L, key=lambda e: (-round(L[e], 7), tuple(sorted(e))))
    H = G.copy()
    cut = set()
    for e in order:
        if nx.number_connected_components(H) >= k:
            break
        u, v = tuple(e)
        H.remove_edge(u, v)
        cut.add(e)
    ric_cut = sum(frozenset(p) in cut for p in pois) / NPOIS
    br = [e for e in kinds if kinds[e] == "bridge"]
    br_cut = (sum(e in cut for e in br) / len(br)) if br else float("nan")
    leid_br_split = (sum(lab[tuple(e)[0]] != lab[tuple(e)[1]] for e in br) / len(br)) if br else float("nan")
    # цена маскировки
    true_k = [kap[e] for e in kinds if kinds[e] != "false"]
    tau = st.median(true_k)
    mstar = []
    for u, v in pois:
        t = len(set(G[u]) & set(G[v]))
        d = max(G.degree(u), G.degree(v))
        mstar.append(max(0.0, (tau * (d + 1) - t) / (1 - tau)) if tau < 1 else float("inf"))
    return dict(auc_all=auc_all, auc_br=auc_br, k=k, leid_in=leid_in, mixed=mixed,
                ric_cut=ric_cut, br_cut=br_cut, leid_br_split=leid_br_split,
                tau=tau, mstar=st.median(mstar),
                kfalse=st.mean(kap[frozenset(p)] for p in pois), ktrue=st.mean(true_k))


if __name__ == "__main__":
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for mode in ("dense", "kg"):
        R = [run(s, mode) for s in range(nseeds)]
        print(f"== {mode}, зёрен {nseeds}")
        for key in R[0]:
            vals = [r[key] for r in R if r[key] == r[key]]
            if vals:
                print(f"  {key:14s} среднее {st.mean(vals):7.3f}  мин {min(vals):7.3f}  макс {max(vals):7.3f}")
