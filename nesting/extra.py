"""Cross the two resolutions and test the original withheld edges."""
import numpy as np
from audit import write, matched, SEEDS, METHODS


def fixed_coarse(left, right, anchors):
    # Keep one and the same parent partition on both sides.
    # Omit the same seed for both arms even if controls use different weights.
    ans = []
    for j, (c, _) in enumerate(anchors):
        l = [(c, f) for i, (_, f) in enumerate(left) if i != j]
        r = [(c, f) for i, (_, f) in enumerate(right) if i != j]
        ans.append(matched(l, r, "fine_exact"))
    return {k: np.mean([row[k] for row in ans]) for k in ans[0]}


def edge_score(held, edges, left, right):
    # Test the *same* links for both methods. A true edge must cross both
    # fine partitions. Null destinations preserve test-target popularity
    # before conditioning on the source, both partitions and exclusions.
    (a, f), (b, g) = left, right
    src, dst = held.T
    valid = (f[src] != f[dst]) & (g[src] != g[dst])
    forbidden = {}
    for u, v in edges:
        forbidden.setdefault(u, set()).add(v)
        forbidden.setdefault(v, set()).add(u)
    for u, v in held:
        forbidden.setdefault(u, set()).add(v)
        forbidden.setdefault(v, set()).add(u)
    # Weighted pool of held-out destinations with no observed direct edge
    # to this source. Unknown true links may still be present.
    pool, weight = np.unique(dst, return_counts=True)
    stats = []
    for x in np.unique(src[valid]):
        y = dst[valid & (src == x)]
        ok = (f[pool] != f[x]) & (g[pool] != g[x]) & ~np.isin(pool, list(forbidden[x]))
        assert ok.any()
        qa, qb = [np.average(c[pool[ok]] == c[x], weights=weight[ok]) for c in [a, b]]
        for target in y:
            stats.append([a[x] == a[target], qa, b[x] == b[target], qb])
    pa, qa, pb, qb = np.mean(stats, axis=0)
    return dict(n=len(stats), n_total=len(held), left_hit=pa, left_null=qa,
                right_hit=pb, right_null=qb, left_excess=pa-qa, right_excess=pb-qb,
                delta=(pb-qb)-(pa-qa))


def run():
    xrows, erows = [], []
    for graph in "ABC":
        data = np.load(f"graphs/{graph}.npz")
        hidden = np.load(f"holdout/{graph}.npz")
        for key in ["und", "truth"]:
            np.testing.assert_array_equal(hidden[key], data[key])
        p = {m: [np.load(f"labels/{graph}{m}{s}.npz")["labels"].astype(np.int64)
                 for s in SEEDS] for m in METHODS}
        parent, child = data["truth"].astype(np.int64)
        for m in "UKJG":
            for anchor, partitions in [("U", p["U"]), ("R", p["R"]),
                                       ("module", [(parent, child)]*len(SEEDS))]:
                xrows.append(dict(graph=graph, baseline=m, method="R", coarse=anchor,
                                  **fixed_coarse(p[m], p["R"], partitions)))
            for s in SEEDS:
                erows.append(dict(graph=graph, baseline=m, method="R", seed=s,
                                  **edge_score(hidden["held"], data["und"], p[m][s], p["R"][s])))
    write("fixed_coarse", xrows)
    write("withheld", erows)
    means = []
    for graph in "ABC":
        for m in "UKJG":
            sub = [r for r in erows if r["graph"] == graph and r["baseline"] == m]
            means.append(dict(graph=graph, baseline=m, method="R",
                              **{k: np.mean([v[k] for v in sub]) for k in sub[0]
                                 if k not in ["graph", "baseline", "method", "seed"]}))
    write("withheld_means", means)


if __name__ == "__main__":
    run()
