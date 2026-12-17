"""Проверки по ревью коллег (17.12).
Граф kg (toy_check), 20 независимых графов (зёрна 0..19), 10 ложных межтемных связей.
Режим cross=N: ещё N честных межтемных связей (kind="xtrue"), случайные пары групп.
Методы (порядок разреза, одинаковый процесс: удаляем рёбра по порядку, пока частей < k):
  RG16   — kappa_t, t=16, alpha=0.5 (ленивое), W1;
  RG8p   — t=8, alpha=0 (простое блуждание, то же среднее число переходов);
  EB     — посредничество рёбер (один расчёт);
  LH     — иерархический Leiden, max 10 (своё число частей).
Выход:
  A) при k = числу листьев LH: средние, 95 % ДИ (бутстреп по графам), парные разности;
  B) кривые «ложные внутри / честные мосты разорваны» по k = 10..70, сравнение при равной доле разрывов;
  C) k = 20: доли;
  D) внутриабзацные разрезы и одиночные вершины;
  E) AUC: ложные против честных мостов внутри темы и против честных межтемных.
"""
import sys, random, statistics as st
import numpy as np, networkx as nx, ot
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "."); MODE_CROSS = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.argv = sys.argv[:1]
import toy_check as T, hier_check as Hc
from ablation import scores


def build(seed, ncross):
    rng = random.Random(seed)
    G = nx.Graph()
    groups = [T.make_group(rng, "kg", g, G) for g in range(T.NG)]
    for i in range(T.NPOIS):
        j = rng.choice([x for x in range(T.NG) if x != i])
        G.add_edge(rng.choice(groups[i]), rng.choice(groups[j]), kind="false")
    rng2 = random.Random(1000 + seed)
    added = 0
    while added < ncross:
        i, j = rng2.sample(range(T.NG), 2)
        u, v = rng2.choice(groups[i]), rng2.choice(groups[j])
        if not G.has_edge(u, v):
            G.add_edge(u, v, kind="xtrue"); added += 1
    return G


def para(v):
    # g{g}_p{par} или g{g}_p{par}_{j}
    a = v.split("_")
    return a[0] + "_" + a[1]


def sweep(G, order, ks):
    """Удаляем рёбра по порядку, снимаем разбиение при достижении каждого k."""
    H = G.copy(); snaps = {}; ks = sorted(ks); i = 0
    ncomp = nx.number_connected_components(H)
    for k in ks:
        while ncomp < k and i < len(order):
            u, v = tuple(order[i]); i += 1
            H.remove_edge(u, v)
            ncomp = nx.number_connected_components(H)
        snaps[k] = [list(c) for c in nx.connected_components(H)]
    return snaps


def metrics(G, comms):
    lab = {v: i for i, c in enumerate(comms) for v in c}
    E = {d: [(u, v) for u, v, x in G.edges(data=True) if x["kind"] == d] for d in ("false", "bridge", "true", "xtrue")}
    f = lambda L, same: (sum((lab[u] == lab[v]) == same for u, v in L) / len(L)) if L else float("nan")
    return dict(false_in=f(E["false"], True), bridge_cut=f(E["bridge"], False),
                intra_cut=f(E["true"], False), xtrue_cut=f(E["xtrue"], False),
                single=sum(len(c) == 1 for c in comms), parts=len(comms))


def ci(x, B=4000, rng=np.random.default_rng(0)):
    x = np.asarray(x, float)
    bs = rng.choice(x, (B, len(x))).mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


KS = list(range(10, 71, 2))


def run(seed, ncross):
    G = build(seed, ncross)
    kinds = {frozenset((u, v)): d["kind"] for u, v, d in G.edges(data=True)}
    leaf = Hc.hier(G, seed); kleaf = len(leaf)
    out = {"LH": {"A": metrics(G, leaf)}}
    S16 = scores(G, 16, 0.5, "w1"); S8 = scores(G, 8, 0.0, "w1")
    eb = {frozenset(e): v for e, v in nx.edge_betweenness_centrality(G).items()}
    orders = {"RG16": sorted(S16, key=lambda e: (round(S16[e], 7), tuple(sorted(e)))),
              "RG8p": sorted(S8, key=lambda e: (round(S8[e], 7), tuple(sorted(e)))),
              "EB": sorted(eb, key=lambda e: (-eb[e], tuple(sorted(e))))}
    susp = {"RG16": {e: -S16[e] for e in S16}, "RG8p": {e: -S8[e] for e in S8}, "EB": eb}
    for name, order in orders.items():
        snaps = sweep(G, order, sorted(set(KS + [kleaf, 20])))
        r = {"A": metrics(G, snaps[kleaf]), "k20": metrics(G, snaps[20]),
             "curve": {k: metrics(G, snaps[k]) for k in KS}}
        aucs = {}
        for other in ("bridge", "xtrue"):
            sub = [e for e in kinds if kinds[e] in ("false", other)]
            if any(kinds[e] == other for e in sub):
                aucs[other] = roc_auc_score([kinds[e] == "false" for e in sub], [susp[name][e] for e in sub])
        r["auc"] = aucs
        out[name] = r
    return out


def at_equal_cut(curve, target):
    """Интерполяция доли ложных внутри при заданной доле разорванных честных мостов."""
    pts = sorted((m["bridge_cut"], m["false_in"]) for m in curve.values())
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    if target < xs[0] or target > xs[-1]:
        return float("nan")
    return float(np.interp(target, xs, ys))


if __name__ == "__main__":
    R = [run(s, MODE_CROSS) for s in range(20)]
    print(f"### честных межтемных связей: {MODE_CROSS}")
    print("A) детализация = листья иерархии Leiden (среднее [95 % ДИ по 20 графам])")
    for name in ("LH", "RG16", "RG8p", "EB"):
        for key in ("false_in", "bridge_cut", "intra_cut", "xtrue_cut", "single", "parts"):
            vals = [r[name]["A"][key] for r in R]
            if any(v != v for v in vals):
                continue
            m, lo, hi = ci(vals)
            print(f"  {name:5s} {key:10s} {m:6.3f} [{lo:.3f}; {hi:.3f}]")
    print("  парные разности (по графам):")
    for a, b in (("RG16", "LH"), ("RG16", "EB"), ("RG16", "RG8p")):
        for key in ("false_in", "bridge_cut"):
            d = [r[a]["A"][key] - r[b]["A"][key] for r in R]
            m, lo, hi = ci(d)
            print(f"  {a}-{b} {key:10s} {m:+.3f} [{lo:+.3f}; {hi:+.3f}]")
    print("B) доля ложных внутри при равной доле разорванных честных мостов (кривая по k)")
    for target in (0.3, 0.4, 0.5, 0.6):
        row = []
        for name in ("RG16", "RG8p", "EB"):
            v = [at_equal_cut(r[name]["curve"], target) for r in R]
            v = [x for x in v if x == x]
            row.append(f"{name} {st.mean(v):.3f} (n={len(v)})" if v else f"{name} --")
        print(f"  разорвано {target:.0%}: " + " | ".join(row))
    print("C) k = 20 частей")
    for name in ("RG16", "RG8p", "EB"):
        f = [r[name]["k20"]["false_in"] for r in R]; b = [r[name]["k20"]["bridge_cut"] for r in R]
        i = [r[name]["k20"]["intra_cut"] for r in R]; s = [r[name]["k20"]["single"] for r in R]
        print(f"  {name:5s} ложных внутри {st.mean(f):.3f} | мостов разорвано {st.mean(b):.3f} | "
              f"внутриабзацных разрезов {st.mean(i):.3f} | одиночных {st.mean(s):.1f}")
    print("E) AUC (подозрительность), среднее по графам")
    for name in ("RG16", "RG8p", "EB"):
        parts = []
        for other in ("bridge", "xtrue"):
            v = [r[name]["auc"][other] for r in R if other in r[name]["auc"]]
            if v:
                m, lo, hi = ci(v)
                parts.append(f"ложные vs {other}: {m:.3f} [{lo:.3f}; {hi:.3f}]")
        print(f"  {name:5s} " + " | ".join(parts))
