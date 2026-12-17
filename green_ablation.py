"""Can a binary bridge flag replace entropy when the target is itself a bridge?"""
from collections import defaultdict
from statistics import mean

import networkx as nx
from scipy.stats import rankdata

from green_benchmark import SOURCES, SEEDS, draw, musique, ranking, save
from green_guard import pair, scores


def controls(raw):
    edges = sorted(raw["ricci"])

    def order(name):
        return rankdata([raw[name][e] for e in edges])

    r, b, g = (order(name) for name in ("ricci", "bridge", "green"))
    out = {k: raw[k] for k in ("ricci", "re", "reg", "betweenness")}
    out["r_flag"] = dict(zip(edges, (r + b)/2))
    out["rg_flag"] = dict(zip(edges, (r + b + g)/3))
    out["bridges_first_ricci"] = dict(zip(edges, r + b*len(edges)))
    return out


def evaluate(panel):
    indexes = panel == "indexes"
    names = SOURCES if indexes else sorted(musique())
    by = defaultdict(list)
    for name in names:
        for seed in SEEDS if indexes else range(51001, 51004):
            data = draw(name, "bridge", seed)
            if data is None:
                continue
            g, [(u, v, z, w)] = data
            h = g.copy()
            h.add_edge(u, w)
            edits = {pair(u, w)}
            edges = {pair(*e) for e in h.edges}
            internal = {pair(*e) for e in nx.bridges(h) if min(h.degree[t] for t in e) > 1}
            assert edits <= internal
            for method, values in controls(scores(h)).items():
                a, b, c = ranking(values, edits, edges)
                matched = ranking(values, edits, internal)[0]
                by[name, method].append((a, b, c, matched))
    for (name, method), vals in sorted(by.items()):
        def avg(col):
            a = [v[col] for v in vals if v[col] is not None]
            return f"{mean(a):.9f}" if a else ""
        yield dict(panel=panel, source=name, method=method, trials=len(vals), auc=avg(0),
                   recall5=avg(1), top1=avg(2), internal_auc=avg(3))


if __name__ == "__main__":
    save("bridge_control.csv", list(evaluate("indexes")) + list(evaluate("musique")))
