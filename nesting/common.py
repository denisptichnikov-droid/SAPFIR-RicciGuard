"""Evaluate all methods on shared fine sizes and the same eligible edges."""
import numpy as np
from audit import METHODS, SEEDS, nesting, write


def standardize(p, methods, fixed=None, omit=None):
    sizes = {}
    rates = {}
    for m in methods:
        v = [nesting(f, c if fixed is None else fixed) for i, (c, f) in enumerate(p[m])
             if i != omit]
        a = np.concatenate([r[0] for r in v])
        h = np.concatenate([r[2] for r in v])
        sizes[m] = np.bincount(a, minlength=len(p[m][0][0])+1)
        rates[m] = np.bincount(a, weights=h, minlength=len(sizes[m])) / np.maximum(sizes[m], 1)
    w = np.minimum.reduce(list(sizes.values()))
    assert w.sum() > 0
    return {m: dict(h90=np.average(rates[m], weights=w), cover=w.sum()/sizes[m].sum(),
                    mass=w.sum()) for m in methods}


def controls(p, held, und, methods):
    # All methods see exactly the same true arcs and candidate destinations.
    # A true pair crossing ALL fine partitions tests the coarser scale alone.
    src, dst = held.T
    valid = np.logical_and.reduce([p[m][1][src] != p[m][1][dst] for m in methods])
    forbidden = {}
    for u, v in np.vstack([und, held]):
        forbidden.setdefault(u, set()).add(v)
        forbidden.setdefault(v, set()).add(u)
    pool, wt = np.unique(dst, return_counts=True)
    stats = {m: [] for m in methods}
    for x in np.unique(src[valid]):
        y = dst[valid & (src == x)]
        ok = ~np.isin(pool, list(forbidden[x]))
        for m in methods:
            f = p[m][1]
            ok &= f[pool] != f[x]
        assert ok.any()
        for m in methods:
            c = p[m][0]
            q = np.average(c[pool[ok]] == c[x], weights=wt[ok])
            stats[m].extend((c[x] == c[z], q) for z in y)
    results = {}
    for m in methods:
        hit, base = np.mean(stats[m], axis=0)
        results[m] = dict(n=int(valid.sum()), total=len(src), hit=hit, null=base, excess=hit-base)
    return results


def run():
    size_rows, edge_rows, bins = [], [], []
    for graph in "ABC":
        p = {m: [np.load(f"labels/{graph}{m}{s}.npz")["labels"].astype(np.int64)
                 for s in SEEDS] for m in METHODS}
        data = np.load(f"graphs/{graph}.npz")
        hidden = np.load(f"holdout/{graph}.npz")
        for key in ["und", "truth"]:
            np.testing.assert_array_equal(hidden[key], data[key])
        for m in METHODS:
            for s, (c, f) in enumerate(p[m]):
                a, b, good, t = nesting(f, c)
                for lo, hi in [(1, 2), (2, 10), (10, 20), (20, 50), (50, 100), (100, len(f)+1)]:
                    k = (a >= lo) & (a < hi)
                    bins.append(dict(graph=graph, method=m, seed=s, minimum=lo,
                                     n=k.sum(), passing=good[k].sum(), vertices=a[k].sum()))
        for methods in ["UR", "URG", METHODS]:
            for anchor in ["own", "U", "R", "module"]:
                if anchor == "own":
                    reps = [standardize(p, methods)]
                else:
                    reps = [standardize(p, methods,
                            data["truth"][0] if anchor == "module" else p[anchor][s][0], s)
                            for s in SEEDS]
                for m in methods:
                    size_rows.append(dict(graph=graph, methods=methods, coarse=anchor, method=m,
                        **{k: np.mean([r[m][k] for r in reps]) for k in reps[0][m]}))
            for s in SEEDS:
                stats = controls({m: p[m][s] for m in methods}, hidden["held"], data["und"], methods)
                for m in methods:
                    edge_rows.append(dict(graph=graph, methods=methods, seed=s, method=m, **stats[m]))
    write("common_sizes", size_rows)
    write("common_edges", edge_rows)
    write("size_bins", bins)


if __name__ == "__main__":
    run()
