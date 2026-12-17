"""Иерархический Leiden как в Microsoft GraphRAG (graspologic hierarchical_leiden,
max_cluster_size=10): сообщество крупнее порога дробится Leiden повторно.
Считаем на уровне листьев и на верхнем уровне:
  доля ложных рёбер внутри одного сообщества,
  доля честных мостов, разорванных между сообществами,
  число сообществ, смешивающих разные вопросы.
Граф kg из toy_check (те же зёрна)."""
import sys, random, statistics as st
import networkx as nx, igraph as ig, leidenalg
sys.path.insert(0, ".")
import toy_check as T

MAXC = 10


def leiden(G, seed):
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    h = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in G.edges()])
    part = leidenalg.find_partition(h, leidenalg.ModularityVertexPartition, seed=seed)
    return [[nodes[m] for m in c] for c in part]


def hier(G, seed, depth=0):
    out = []
    for c in leiden(G, seed):
        if len(c) > MAXC and depth < 5:
            sub = G.subgraph(c)
            parts = hier(nx.Graph(sub), seed, depth + 1)
            if len(parts) == 1:
                out.append(c)
            else:
                out += parts
        else:
            out.append(c)
    return out


def stats(G, comms, pois, bridges):
    lab = {v: i for i, c in enumerate(comms) for v in c}
    grp = nx.get_node_attributes(G, "grp")
    fin = sum(lab[u] == lab[v] for u, v in pois) / len(pois)
    bsplit = sum(lab[u] != lab[v] for u, v in bridges) / len(bridges)
    mixed = sum(len({grp[v] for v in c}) > 1 for c in comms)
    return fin, bsplit, mixed, len(comms)


def run(seed):
    rng = random.Random(seed)
    G = nx.Graph()
    groups = [T.make_group(rng, "kg", g, G) for g in range(T.NG)]
    pois = []
    for i in range(T.NPOIS):
        j = rng.choice([x for x in range(T.NG) if x != i])
        u, v = rng.choice(groups[i]), rng.choice(groups[j])
        G.add_edge(u, v, kind="false")
        pois.append((u, v))
    bridges = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "bridge"]
    top = stats(G, leiden(G, seed), pois, bridges)
    leaf = stats(G, hier(G, seed), pois, bridges)
    return top, leaf


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    R = [run(s) for s in range(n)]
    for name, k in (("верхний уровень", 0), ("листья иерархии (max 10)", 1)):
        f = [r[k][0] for r in R]; b = [r[k][1] for r in R]; m = [r[k][2] for r in R]; c = [r[k][3] for r in R]
        print(f"{name}: ложных внутри {st.mean(f):.2f} (макс {max(f):.2f}), "
              f"честных мостов разорвано {st.mean(b):.2f} (макс {max(b):.2f}), "
              f"смешанных сообществ {st.mean(m):.1f}, сообществ {st.mean(c):.1f}")
