"""Reproduce the paired summaries, using the published count tables alone."""
import argparse
import csv
import numpy as np

from sensitivity.insertions.experiment import (
    BUDGETS, CACHE, HERE, PANELS, METHODS, cases, check12, raw_geometry, write,
)

# B=20 is impossible on F1DB, B=24 is also impossible on OpenFlights.
# The same panels, seeds and targets retained as a core are used within a row family.
COHORTS = {
    "all7": (PANELS, 16),
    "equal5families": (PANELS, 16),
    "dev4": (cases.PANELS, 16),
    "web3": (cases.WEBKB, 24),
    "to20_6": (tuple(p for p in PANELS if p != "f1db"), 20),
    "to24_5": (tuple(p for p in PANELS if p not in ("f1db", "openflights")), 24),
}
BOOT = 10_000


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def collect():
    records = []
    for p in PANELS:
        for seed in cases.SEEDS:
            rows = read(CACHE / f"{p}_{seed}.csv")
            for r in rows:
                assert r["panel"] == p and int(r["seed"]) == seed
            # For "first" the switch assigns every conflict to subjects.
            # Store a shared row only if all 9 methods agree on every count.
            for k in sorted({int(x["goals"]) for x in rows}):
                block = [r for r in rows if int(r["goals"]) == k and r["mode"] == "first"]
                assert sorted(r["method"] for r in block) == sorted(METHODS)
                assert len({tuple(v for k, v in r.items() if k != "method") for r in block}) == 1
                records.append(dict(block[0], method="shared"))
                records.extend(r for r in rows if int(r["goals"]) == k and r["mode"] == "second")
    write(HERE / "runs.csv", records)


def expand(rows):
    for row in rows:
        mode = row["mode"]
        assert mode in ("first", "second")
        assert (row["method"] == "shared") == (mode == "first")
        for method in (METHODS if mode == "first" else [row["method"]]):
            yield dict(row, method=method)


def vector(row):
    x = {k:int(v) for k,v in row.items() if k not in ("panel", "mode", "method")}
    k, n = x["goals"], x["n"]
    c, w, a = x["correct"], x["wrong"], x["abstain"]
    assert c+w+a == k and x["core_correct"] + x["core_wrong"] + x["core_abstain"] == 4
    assert k <= x["conflicts"] <= n and x["joint"] <= c <= x["overall"] <= n
    assert n-x["conflicts"] <= x["overall"]
    if k == BUDGETS[0]:
        assert (c,w,a) == (x["core_correct"],x["core_wrong"],x["core_abstain"])
    if row["mode"] == "second" and row["method"] == "subjects":
        assert a == k
    return np.array([c/k, w/k, a/k, x["joint"]/k, x["overall"]/n, x["conflicts"]/n,
                     (x["core_correct"]-x["core_wrong"])/4]) * 100


def summarize(rows):
    refs = { (r["panel"], int(r["goals"]), int(r["seed"]), r["mode"], r["method"]):vector(r)
             for r in rows }
    assert len(refs) == len(rows)
    keys = [(p, k, s, m, method) for p in PANELS for k in BUDGETS
            if k <= {"f1db":16, "openflights":20}.get(p, 24)
            for s in cases.SEEDS for m in ("first", "second") for method in METHODS]
    if set(refs) != set(keys):
        raise ValueError(f"Unmatched panel: {sorted(set(keys) ^ set(refs))[:3]}")
    peers = check12(rows)
    assert peers == 7 * len(cases.SEEDS) * 2 * len(PANELS)
    print(f"{peers} method-runs with 12 insertions agree with the archived pilot")
    rng = np.random.default_rng(945103)
    s = len(cases.SEEDS)
    weights = {p:rng.multinomial(s, [1/s]*s, BOOT) / s for p in PANELS}
    for group, (panels, cap) in COHORTS.items():
        wt = np.array([1/len(panels)] * len(panels))
        if group == "equal5families":
            wt = np.array([.2 if p in cases.PANELS else .2/3 for p in panels])
        assert abs(sum(wt)-1) < 1e-12
        for k in BUDGETS:
            if k > cap:
                continue
            cube = np.array([[[[refs[p, k, seed, mode, method] for method in METHODS]
                               for mode in ("first", "second")] for seed in cases.SEEDS]
                             for p in panels])
            point = (wt[:,None,None,None] * cube.mean(axis=1)).sum(axis=0)
            utility = (cube[...,0]-cube[...,1]).mean(axis=2)
            draws = sum(wt[i] * (weights[p] @ utility[i]) for i,p in enumerate(panels))
            if k == BUDGETS[0]:
                baseline = draws
                first_point = point
            for j, method in enumerate(METHODS):
                c,w,a,joint,overall,conflicts,core = point[:, j].mean(axis=0)
                precision = 100*c/(c+w) if c+w else None
                # Both methods see the same graph with the same insertions.
                diff = draws[:,j]-draws[:,0]
                delta = draws[:,j]-baseline[:,j]
                ref = METHODS.index("route_t16")
                delta16 = draws[:,j]-draws[:,ref]
                a16, b16 = np.percentile(delta16, [2.5,97.5])
                ref_u1 = point[:,ref,0].mean()-point[:,ref,1].mean()
                lo, hi = np.percentile(diff, [2.5,97.5])
                left, right = np.percentile(delta, [2.5,97.5])
                base_u1 = first_point[:, j, 0].mean()-first_point[:, j, 1].mean()
                stats = dict(correct=c, wrong=w, abstain=a, coverage=c+w, precision=precision,
                             joint=joint, u1=c-w, u2=c-2*w, overall=overall, conflicts=conflicts,
                             first_u1=point[0,j,0]-point[0,j,1],
                             second_u1=point[1,j,0]-point[1,j,1],
                             core4_u1=core, u1_vs_subjects=c-w-point[:,0,0].mean()+point[:,0,1].mean(),
                             lo=lo, hi=hi, u1_vs_budget4=c-w-base_u1, lo4=left, hi4=right,
                             u1_vs_t16=c-w-ref_u1, lo16=a16, hi16=b16)
                yield dict(cohort=group, graphs=len(panels), budget=k, method=method,
                           **{name:round(float(v),6) if v is not None else "" for name,v in stats.items()})


def check_lp():
    """Compare the sparse-query solver against the all-edge reference."""
    import networkx as nx
    from multiscale import multiscale, TIMES

    g = nx.disjoint_union(nx.barbell_graph(3, 1), nx.path_graph(5))
    required = {cases.pair(*e) for e in g.edges}
    reference = multiscale(g)
    test = raw_geometry(g, required)
    for e in required:
        for t in TIMES:
            assert abs(test[e][f"route_t{t}"] - reference[f"t{t}"][e]) < 1e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Rebuild runs.csv from local caches")
    parser.add_argument("--check", action="store_true", help="Check the published roll-up without writing")
    args = parser.parse_args()
    if args.collect:
        collect()
    rows = list(expand(read(HERE / "runs.csv")))
    summary = list(summarize(rows))
    file = HERE / "summary.csv"
    if args.check:
        check_lp()
        expected = read(file)
        for actual, saved in zip(summary, expected, strict=True):
            for k,v in actual.items():
                if str(v) != saved[k]:
                    assert np.isclose(float(v), float(saved[k]), atol=1e-6, rtol=0), (actual,k)
    else:
        write(file, summary)
    print(len(rows), "method-runs,", len(summary), "summary rows")


if __name__ == "__main__":
    main()
