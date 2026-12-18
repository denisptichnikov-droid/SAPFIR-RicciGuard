"""Summarise outcomes with the question as the unit for paired bootstrapping."""
import argparse
import csv
from collections import Counter

import numpy as np

from mixing.docs.cache import HERE, CACHE, load, GRID
from mixing.docs.experiment import METHODS, RULES
from sensitivity.docs.experiment import DENSITIES, write

OLD = HERE.parents[1] / "sensitivity" / "docs" / "summary.csv"
FIELDS = ("clean", "post", "separated", "joint", "lost")
VIEWS = ("given", "top10")
PICKS = 10000


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(x):
    return round(float(x), 6) if abs(x) > 5e-7 else 0.


def collect(panels, file, column, methods):
    rows = read(CACHE / file)
    table = {(int(r["id"]), int(r["edges"]), r[column]):r for r in rows}
    assert len(rows) == len(table) == len(panels)*len(DENSITIES)*len(methods)
    keys = [k for k in rows[0] if k not in ("id", "edges", column)]
    arr = np.array([[[[float(table[p["id"],m,name][k]) for k in keys]
                      for name in methods] for m in DENSITIES] for p in panels])
    return {k:arr[:, :, :, j] for j,k in enumerate(keys)}


def views(panels):
    return {"given":np.ones(len(panels)), "top10":np.array([p["hit"] for p in panels])}


def slices(x):
    yield "all", x
    for i, m in enumerate(DENSITIES):
        yield str(m), x[:,i:i+1]


def summary(data, panels):
    for view, hits in views(panels).items():
        mask = hits[:,None,None]
        for m, block in slices(data["joint"]):
            denominator = block.shape[0] * block.shape[1]
            subset = {k:dict(slices(data[k]))[m] for k in FIELDS}
            for j, method in enumerate(METHODS):
                scores = {k:fmt((100*mask*x)[:, :, j].mean()) for k,x in subset.items()}
                yield dict(view=view, edges=m, method=method, questions=len(hits),
                           available=int(sum(hits)), observations=denominator,
                           joint_count=int((block*mask)[:,:,j].sum()), **scores,
                           split_available=fmt(100*(subset["separated"]*mask)[:,:,j].sum()/
                                                   (hits.sum()*block.shape[1])))


def contrasts(data, audit, panels):
    weights = np.random.default_rng(864159).multinomial(
        len(panels), [1/len(panels)]*len(panels), size=PICKS) / len(panels)
    for view, hits in views(panels).items():
        scores = {m:data["joint"][:,:,j] for j,m in enumerate(METHODS)}
        for t in (16,96,128):
            for name in ("relative", "reverse"):
                scores[f"{name}{t}"] = audit[name+"_joint"][:,:,GRID.index(t)]
        levels = np.stack([value.mean(axis=1)*hits*100 for value in scores.values()], axis=1)
        draws = weights @ levels
        names = list(scores)
        for i, m in enumerate(names):
            for ref in ("leiden", "t96", "t16", "t2", "betweenness", "tv_mix", "adaptive",
                        "relative96", "relative128", "t128", "tv_contrast"):
                if m == ref or (m not in ("mix","contrast") and ref not in ("t96", "t16", "leiden", "t128")):
                    continue
                j = names.index(ref)
                lo, hi = np.percentile(draws[:,i] - draws[:,j], [2.5, 97.5])
                yield dict(view=view, method=m, reference=ref, joint=fmt(levels[:,i].mean()),
                           ref_joint=fmt(levels[:,j].mean()),
                           delta_pp=fmt((levels[:,i]-levels[:,j]).mean()),
                           lo_pp=fmt(lo), hi_pp=fmt(hi))


def tie_summary(audit):
    flags = ("tied", "flat", "zero", "top_tie", "reverse_change", "scale_change", "flat_clean")
    for m, block in slices(audit["joint"]):
        for j,t in enumerate(GRID):
            counts = {k:int(dict(slices(audit[k]))[m][:,:,j].sum()) for k in flags}
            joint = {k:fmt(100*dict(slices(audit[k]))[m][:,:,j].mean())
                     for k in ("joint", "reverse_joint", "relative_joint")}
            maxima = dict(slices(audit["maximum"]))[m][:,:,j]
            yield dict(edges=m, t=t, graphs=block.shape[0]*block.shape[1],
                       **counts, median_max=f"{np.median(maxima):.5e}", **joint)


def times(data, panels):
    for view, hits in views(panels).items():
        selected = hits.astype(bool)
        for m, block in slices(data["joint"][selected]):
            counts = {t:int(block[:,:,METHODS.index(f"t{t}")].sum()) for t in GRID}
            best = [t for t, n in counts.items() if n == max(counts.values())]
            for rule in (*RULES, "adaptive"):
                j = METHODS.index(rule)
                t0, t1 = (dict(slices(data[k][selected]))[m][:,:,j] for k in ("t0", "t1"))
                freq = Counter(t1.ravel())
                active = block[:,:,j]
                yield dict(view=view, edges=m, rule=rule, graphs=t1.size,
                           changed=int((t0!=t1).sum()), mode=int(min(t for t in freq if freq[t]==max(freq.values()))),
                           best_fixed="|".join(map(str,best)),
                           best_fixed_pp=fmt(100*max(counts.values())/(active.shape[1]*len(panels))),
                           delta_to_best_pp=fmt(100*(active.sum()-max(counts.values())) /
                                                (active.shape[1]*len(panels))),
                           **{f"t{t}":freq[t] for t in GRID})


def verify():
    panels = load()
    rows = read(HERE / "summary.csv")
    table = {(r["view"], r["edges"], r["method"]):r for r in rows}
    assert len(table) == len(rows) == len(VIEWS)*(1+len(DENSITIES))*len(METHODS)
    for r in rows:
        assert float(r["joint"]) <= min(float(r["post"]), float(r["separated"]))
        assert float(r["post"]) <= 100*int(r["available"])/int(r["questions"]) + 1.e-6
        if r["edges"] == "all":
            for k in FIELDS:
                mean = np.mean([float(table[r["view"],str(m),r["method"]][k]) for m in DENSITIES])
                assert abs(float(r[k])-mean) < 1.1e-6
    checked = 0
    for old in read(OLD):
        if int(old["n"]) != len(panels):
            continue
        key = (old["view"], old["edges"], old["method"].removesuffix("_fixed"))
        if key in table:
            assert old["method"] == "leiden" or old["method"].endswith("_fixed")
            for k in FIELDS:
                assert abs(100*int(old[k])/len(panels) - float(table[key][k])) < 1.e-6
            checked += 1
    assert checked == 100
    audit = read(HERE / "ties.csv")
    assert len(audit) == len(GRID)*(len(DENSITIES)+1)
    for r in audit:
        assert 0 <= int(r["zero"]) <= int(r["flat"]) <= int(r["tied"]) <= int(r["graphs"])
        assert abs(float(r["joint"])-float(table["given",r["edges"],"t"+r["t"]]["joint"])) < 1.e-6
    for r in read(HERE / "times.csv"):
        assert int(r["graphs"]) == sum(int(r[f"t{t}"]) for t in GRID)
    for r in read(HERE / "contrasts.csv"):
        assert abs(float(r["joint"])-float(r["ref_joint"])-float(r["delta_pp"])) < 1.1e-6
    print("Validated",len(rows),"summary rows, including",checked,"previously published rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the published tables only")
    if not parser.parse_args().check:
        panels = load()
        runs = collect(panels, "runs.csv", "method", METHODS)
        audit = collect(panels, "audit.csv", "time", tuple(map(str, GRID)))
        assert (runs["joint"] == runs["post"]*runs["separated"]).all()
        for k in ("k0", "k1"):
            assert (runs[k] == runs[k][:,:,:1]).all()
        assert (runs["joint"][:,:,-len(GRID):] == audit["joint"]).all()
        write(HERE / "summary.csv", summary(runs, panels))
        write(HERE / "contrasts.csv", contrasts(runs, audit, panels))
        write(HERE / "ties.csv", tie_summary(audit))
        write(HERE / "times.csv", times(runs, panels))
    verify()


if __name__ == "__main__":
    main()
