"""Explore 5% prefiltering on the shared HotpotQA document perturbations.

Mirror prefilter/prefilter.py: remove edges only to build Leiden communities.
The evaluation tests support co-location and inserted endpoints in different
groups, NOT whether the prefilter marked the inserted edge.
"""
import hotpot_surgery as hs
import multi_summary as ms
from multiscale import multiscale
import ricciguard as rg
from scale_benchmark import write_csv

OUT = hs.ROOT / "results" / "hotpot_filter"
SCORES = ("flow", "t16")
METHODS = ("leiden", "flow_filter", "flow_cut", "t16_filter", "t16_cut")
Q = 0.05


def partition(g, scores, seed):
    """Top raw scores, ties by edge ID, using Python round as in the original."""
    filtered = g.copy()
    dropped = sorted(scores, key=lambda e: (-scores[e], e))[:round(Q*g.number_of_edges())]
    filtered.remove_edges_from(dropped)
    labels = rg.leiden(filtered, seed)
    k = len(set(labels.values()))
    matched = rg.cut(g, scores, k)
    assert len(set(matched.values())) == k
    return labels, matched, dropped


def methods(g, seed):
    yield "leiden", rg.leiden(g, seed), []
    for name, scores in (("flow", rg.evolve(g, steps=10)[1]), ("t16", multiscale(g)["t16"])):
        filtered, direct, dropped = partition(g, scores, seed)
        yield name + "_filter", filtered, dropped
        yield name + "_cut", direct, []


def evaluate(docs):
    for i, d in enumerate(docs):
        graphs, (u, v), edge = hs.prepare(d, i)
        if edge is None:
            continue
        x, y = edge
        seed = 8000 + i
        for knn, g in graphs.items():
            h = g.copy()
            h.add_edge(x, y)
            for left, right in zip(methods(g, seed), methods(rg.unit_graph(h), seed), strict=True):
                name, a, drop0 = left
                other, b, drop1 = right
                assert name == other
                post, separated = int(b[u] == b[v]), int(b[x] != b[y])
                yield dict(id=d["id"], seed=seed, knn=knn, method=name,
                           edges=g.number_of_edges(), drop0=len(drop0), drop1=len(drop1),
                           flagged=int(tuple(sorted(edge)) in drop1), k0=len(set(a.values())),
                           k1=len(set(b.values())), clean=int(a[u] == a[v]),
                           post=post, separated=separated, joint=post*separated)


def microsoft_ids():
    return set((hs.ROOT / "data/ms_hotpot/ids.txt").read_text(encoding="utf-8").splitlines())


def summarize(rows, ms_ids):
    """Paired differences per density. The Microsoft overlap reuses questions."""
    lookup = {(r["knn"], r["method"], r["id"]): r for r in rows}
    ordered = [r["id"] for r in rows if r["knn"] == 1 and r["method"] == "leiden"]
    if (len(rows) != len(lookup) or len(rows) != len(ordered)*len(METHODS)*len(hs.FIELDS)
            or not ms_ids or not ms_ids.issubset(ordered)):
        raise ValueError("unmatched question panels")
    pairs = [(m, "leiden") for m in METHODS[1:]]
    pairs += [(m+"_filter", m+"_cut") for m in SCORES]
    for panel, ids in (("all", ordered), ("ms_overlap", [i for i in ordered if i in ms_ids])):
        w = ms.boot(len(ids))
        for k in hs.FIELDS:
            for method, ref in pairs:
                a, b = ([lookup[k, m, i] for i in ids] for m in (method, ref))
                for metric in hs.METRICS:
                    x = [r[metric] for r in a]
                    y = [r[metric] for r in b]
                    result = ms.calc(x, y, w)
                    yield dict(panel=panel, knn=k, method=method, reference=ref, metric=metric,
                               questions=len(ids), count=sum(x), ref_count=sum(y),
                               **{name: f"{result[key]:.6f}" for name, key in [
                                   ("pct", "value"), ("ref_pct", "reference_value"),
                                   ("delta_pp", "delta"), ("lo_pp", "lo"), ("hi_pp", "hi")]})


if __name__ == "__main__":
    runs = list(evaluate(hs.source()))
    summary = list(summarize(runs, microsoft_ids()))
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUT / "runs.csv", runs)
    write_csv(OUT / "summary.csv", summary)
