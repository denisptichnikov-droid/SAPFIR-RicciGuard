"""Summarize the paired MultiHop-RAG experiment, keeping graph counts distinct."""
import argparse
import csv
from functools import lru_cache

import numpy as np

from sensitivity.docs.experiment import (
    CACHE, DENSITIES, FAMILIES, HERE, METHODS, SIZES, load, write,
)

VIEWS = ("given", "top10")
PICKS = 10000
COLUMNS = ("clean", "post", "joint", "lost", "separated", "flagged", "k0", "k1")


def collect(parts, panels):
    rows = {}
    for i in range(parts):
        with (CACHE / f"part_{i}_{parts}.csv").open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                key = (int(r["id"]), int(r["m"]), r["method"])
                assert key not in rows
                rows[key] = [int(r[c]) for c in COLUMNS]
    assert len(rows) == len(panels)*len(METHODS)*len(DENSITIES)
    values = np.array([[[rows[p["id"], m, name] for name in METHODS]
                        for m in DENSITIES] for p in panels])
    data = {field: values[:, :, :, i] for i, field in enumerate(COLUMNS)}
    assert (data["joint"] == data["post"]*data["separated"]).all()
    assert (data["lost"] == data["clean"]*(1-data["post"])).all()
    assert (data["flagged"][:, :, METHODS.index("rank_filter")] == 1).all()
    assert (data["post"][:, :, METHODS.index("rank_filter")] == data["clean"][:, :, 0]).all()
    assert METHODS[0] == "leiden"
    for f in FAMILIES:
        for period in ("k0", "k1"):
            k = data[period]
            assert (k[:, :, METHODS.index(f+"_filter")] == k[:, :, METHODS.index(f+"_matched")]).all()
            assert (k[:, :, METHODS.index(f+"_fixed")] == k[:, :, 0]).all()
    return data


def views(panels):
    return {"given": np.ones(len(panels), dtype=int),
            "top10": np.array([p["hit"] for p in panels])}


def fmt(x):
    return f"{0 if abs(x) < .00005 else x:.4f}"


@lru_cache(maxsize=None)
def paired_ci(n, wins, losses):
    """Ordinary paired bootstrap of ternary (+1, 0, -1) per-question differences."""
    rng = np.random.default_rng(57699 + 1000000*n + 1000*wins + losses)
    draws = rng.multinomial(n, [wins/n, losses/n, 1-(wins+losses)/n], size=PICKS)
    return np.percentile(100*(draws[:,0]-draws[:,1])/n, [2.5, 97.5])


def contrast(delta):
    wins, losses = int(sum(delta > 0)), int(sum(delta < 0))
    lo, hi = paired_ci(len(delta), wins, losses)
    return dict(delta_pp=fmt(100*delta.mean()), lo_pp=fmt(lo), hi_pp=fmt(hi))


def summary(data, panels):
    for view, hits in views(panels).items():
        for n in SIZES:
            available = hits[:n]
            assert available.sum() > 0
            for i, m in enumerate(DENSITIES):
                counts = {k: available @ matrix[:n, i] for k, matrix in data.items()}
                joint = data["joint"][:n, i]*available[:, None]
                for j, name in enumerate(METHODS):
                    yield dict(view=view, n=n, available=available.sum(), edges=m, method=name,
                               **{k:counts[k][j] for k in ("clean", "post", "joint", "lost", "separated")},
                               flagged=counts["flagged"][j] if name.endswith("_filter") else "",
                               k0=fmt(counts["k0"][j]/available.sum()),
                               k1=fmt(counts["k1"][j]/available.sum()),
                               joint_pct=fmt(100*counts["joint"][j]/n),
                               **contrast(joint[:,j] - joint[:,0]))


def controls(data, panels):
    for view, hits in views(panels).items():
        for i, m in enumerate(DENSITIES):
            joint = data["joint"][:, i] * hits[:, None]
            for f in FAMILIES:
                a = joint[:, METHODS.index(f+"_filter")]
                b = joint[:, METHODS.index(f+"_matched")]
                yield dict(view=view, n=len(hits), edges=m, family=f, filtered=a.sum(),
                           matched=b.sum(), **contrast(a-b))


def aggregate(data, panels):
    """Average over edge budgets per question, then bootstrap whole questions."""
    n = len(panels)
    weights = np.random.default_rng(55381).multinomial(n, [1/n]*n, size=PICKS) / n
    for view, hits in views(panels).items():
        keys = ("clean", "post", "joint", "lost")
        values = {k: 100*data[k].mean(axis=1)*hits[:, None] for k in keys}
        joint = values["joint"]
        diff = joint - joint[:,[0]]
        lo, hi = np.percentile(weights @ diff, [2.5, 97.5], axis=0)
        for j, method in enumerate(METHODS):
            yield dict(view=view, n=n, method=method,
                       **{k+"_pct":fmt(values[k][:,j].mean()) for k in keys},
                       delta_pp=fmt(diff[:,j].mean()), lo_pp=fmt(lo[j]), hi_pp=fmt(hi[j]))


def paired_methods(data, panels):
    """Use a single resample per question across all five density levels."""
    n = len(panels)
    weights = np.random.default_rng(55381).multinomial(n, [1/n]*n, size=PICKS) / n
    pairs = [("adaptive_filter", name+"_filter")
             for name in ("betweenness", "jaccard", "t8", "t16", "flow")]
    pairs += [("t8_"+mode, name+"_"+mode) for mode in ("filter", "fixed")
              for name in ("t1", "t4", "t16", "t24", "tv16", "betweenness", "jaccard")]
    pairs += [(f+"_filter", f+"_matched") for f in FAMILIES]
    for view, hits in views(panels).items():
        values = 100 * data["joint"].mean(axis=1) * hits[:, None]
        for method, ref in pairs:
            a = values[:, METHODS.index(method)]
            b = values[:, METHODS.index(ref)]
            delta = a-b
            lo, hi = np.percentile(weights @ delta, [2.5, 97.5])
            yield dict(view=view, n=n, method=method, reference=ref, pct=fmt(a.mean()),
                       ref_pct=fmt(b.mean()), delta_pp=fmt(delta.mean()), lo_pp=fmt(lo), hi_pp=fmt(hi))


def sampling(data, panels):
    """Distribution of method-minus-Leiden over paired subsets of the observed pool."""
    n = len(panels)
    rng = np.random.default_rng(3991)
    methods = ["louvain", "flow_filter", "jaccard_filter", "betweenness_filter",
               "tv16_filter", "adaptive_filter", *(f"t{t}_filter" for t in (1,4,8,16,24))]
    order = np.argsort(rng.random((PICKS, n)), axis=1)
    for count in SIZES:
        weights = np.zeros((PICKS, n))
        np.put_along_axis(weights, order[:,:count], 100/count, axis=1)
        for view, hits in views(panels).items():
            for i, m in enumerate(DENSITIES):
                joint = data["joint"][:,i]*hits[:,None]
                delta = joint[:, [METHODS.index(name) for name in methods]] - joint[:,[0]]
                lo, hi = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
                for j, method in enumerate(methods):
                    yield dict(view=view, n=count, edges=m, method=method,
                               full_delta_pp=fmt(100*delta[:,j].mean()),
                               subset_lo_pp=fmt(lo[j]), subset_hi_pp=fmt(hi[j]))


def verify():
    """Consistency of published tables without a cache, network, or recomputation."""
    panels = load()
    with (HERE / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {(r["view"], int(r["n"]), int(r["edges"]), r["method"]):r for r in rows}
    assert len(rows) == len(by_key) == len(VIEWS)*len(SIZES)*len(DENSITIES)*len(METHODS)
    for view, hits in views(panels).items():
        for n in SIZES:
            available = sum(hits[:n])
            for m in DENSITIES:
                base = by_key[view, n, m, "leiden"]
                for name in METHODS:
                    row = by_key[view, n, m, name]
                    assert int(row["available"]) == available
                    assert 0 <= int(row["joint"]) <= int(row["post"]) <= available
                    assert 0 <= int(row["joint"]) <= int(row["separated"]) <= available
                    assert int(row["lost"]) <= int(row["clean"]) <= available
                    assert row["joint_pct"] == fmt(100*int(row["joint"])/n)
                    assert abs(float(row["delta_pp"])-100*(int(row["joint"])-int(base["joint"]))/n) < .00006
                    if name.endswith("_fixed") or name.endswith("_matched"):
                        ref = "leiden" if name.endswith("_fixed") else name.removesuffix("_matched")+"_filter"
                        assert all(row[field] == by_key[view,n,m,ref][field] for field in ("k0","k1"))
                control = by_key[view,n,m,"rank_filter"]
                assert int(control["flagged"]) == available and control["post"] == base["clean"]
    with (HERE / "mean.csv").open(encoding="utf-8", newline="") as stream:
        means = list(csv.DictReader(stream))
    assert len(means) == len(VIEWS)*len(METHODS)
    for row in means:
        for field in ("clean", "post", "joint", "lost"):
            n = max(SIZES)
            total = sum(int(by_key[row["view"], n, m, row["method"]][field]) for m in DENSITIES)
            assert abs(float(row[field+"_pct"])-100*total/(n*len(DENSITIES))) < .00006
    print("Validated", len(rows), "summary rows and", len(means), "averages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="check the published summaries offline")
    args = parser.parse_args()
    if args.check:
        verify()
        raise SystemExit(0)
    panels = load()
    data = collect(args.parts, panels)
    for name, function in (("summary", summary), ("matched", controls),
                           ("mean", aggregate), ("comparisons", paired_methods), ("subsets", sampling)):
        write(HERE / (name+".csv"), function(data, panels))
    print("Validated", data["joint"].size, "paired graph/method rows")
    verify()
