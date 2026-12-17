"""Reanalyse matched-K cuts on the ten fact panels from results/scale.

The sole input for the default run is the saved per-seed CSVs. --replay also
reconstructs paired target outcomes on all ten panels, using the geometry cache
when available. 'net_drop' is a net change. Only 'common_loss' conditions on
both methods giving the correct answer to the same target before injection.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "flow_effect"
METHODS = ("flow", "leiden")
PANELS = {
    **dict.fromkeys(("geo", "twowiki", "hubs"), range(501, 517)),
    **dict.fromkeys(("fresh_geo", "fresh_twowiki", "fresh_hubs"), range(1501, 1517)),
    **dict.fromkeys(("heldwiki", "kinship", "media", "nobel"), range(15001, 15013)),
}
DEN = dict(separated="goals", broken_separated="goals", joint="goals",
           target="goals", overall="n", clean="n", net_drop="n")
TARGET_DEN = dict(common_loss="common", pretarget="goals", target_drop="goals")


def decompose(row):
    """One target per inserted edge. Broken means the true chain is split."""
    counts = {k: int(row[k]) for k in (
        "k0", "k1", "n", "goals", "inserts", "inside_k", "joint", "target", "overall", "clean")}
    separated = counts["inserts"] - counts["inside_k"]
    if not (0 < counts["goals"] == counts["inserts"] <= counts["n"]
            and 0 <= counts["joint"] <= separated <= counts["goals"]
            and counts["joint"] <= counts["target"] <= min(counts["goals"], counts["overall"])
            and 0 <= counts["clean"] <= counts["n"] and counts["overall"] <= counts["n"]):
        raise ValueError(f"inconsistent matched-cut counts: {counts}")
    return dict(counts, separated=separated, broken_separated=separated-counts["joint"],
                net_drop=counts["clean"]-counts["overall"])


def load(panel):
    rows = {}
    with (ROOT / "scale" / f"{panel}.csv").open(encoding="utf-8", newline="") as src:
        for r in csv.DictReader(src):
            if r["method"] not in METHODS:
                continue
            key = int(r["seed"]), r["method"]
            if key in rows:
                raise ValueError(f"duplicate {panel} {key}")
            rows[key] = decompose(r)
    if set(rows) != {(s, m) for s in PANELS[panel] for m in METHODS}:
        raise ValueError(f"missing or extra seed/method pair in {panel}")
    for seed in PANELS[panel]:
        for field in ("k0", "k1", "goals", "n"):
            if rows[seed, "flow"][field] != rows[seed, "leiden"][field]:
                raise ValueError(f"unmatched {field} in {panel} {seed}")
    return rows


def contrasts(panel, rows, denominators):
    # Same paired multinomial resampling as multi_summary.boot/calc. Keep
    # numerator and denominator paired when the number of targets varies.
    seeds = PANELS[panel]
    n = len(seeds)
    w = np.random.default_rng(41312).multinomial(n, [1/n]*n, size=10_000)
    for metric, field in denominators.items():
        den = np.array([rows[s, "flow"][field] for s in seeds])
        a, b = [np.array([rows[s, m][metric] for s in seeds]) for m in METHODS]
        total = den.sum()
        if total <= 0:
            raise ValueError(f"empty denominator for {panel} {metric}")
        sampled = w @ den
        ok = sampled > 0
        lo, hi = np.quantile(100 * (w @ (a-b))[ok] / sampled[ok], [.025, .975])
        yield dict(panel=panel, metric=metric, runs=n, flow_num=a.sum(), leiden_num=b.sum(),
                   denominator=total, flow_pct=f"{100*a.sum()/total:.6f}",
                   leiden_pct=f"{100*b.sum()/total:.6f}", delta_pp=f"{100*(a-b).sum()/total:.6f}",
                   lo_pp=f"{lo:.6f}", hi_pp=f"{hi:.6f}", valid_draws=ok.sum())


def replay(panel, rows):
    """Recover intersections not identifiable from marginal CSV counts."""
    import scale_benchmark as sb
    import ricciguard as rg
    import external as ex

    seen = set()
    canonical_lengths = None
    for (seed, g, h, inserts, _, ids, predict, _), paths, transfer in sb.panel(panel):
        if seed in seen:
            raise ValueError(f"duplicate replay {panel} {seed}")
        seen.add(seed)
        p, q = rg.leiden(g, seed), rg.leiden(h, seed)
        k0, k1 = len(set(p.values())), len(set(q.values()))
        if transfer:
            import hybrid4_geometry
            from multi_run import pair

            canonical, mapping = transfer
            if canonical_lengths is None:
                canonical_lengths = ex.lengths(canonical)
            before_lengths = {pair(mapping[u], mapping[v]): d
                              for (u, v), d in canonical_lengths.items()}
            after_lengths = hybrid4_geometry.geometry(h)[1]
        elif panel.endswith("hubs"):
            from bridge_fast import evolve

            before_lengths, after_lengths = evolve(g)[1], evolve(h)[1]
        else:
            before_lengths, after_lengths = ex.lengths(g), ex.lengths(h)
        parts = {"leiden": (p, q), "flow": (rg.cut(g, before_lengths, k0),
                                             rg.cut(h, after_lengths, k1))}
        common = set(ids)
        after = {}
        for m, (clean, attacked) in parts.items():
            r = rows[seed, m]
            pre = predict(clean, False)
            post = predict(attacked, True)
            before = {i for i in ids if pre[i] == "C"}
            after[m] = {i for i in ids if post[i] == "C"}
            common &= before
            check = dict(k0=k0, k1=k1, n=len(post), goals=len(ids), inserts=len(inserts),
                         inside_k=sum(attacked[u] == attacked[v] for u, v in inserts),
                         joint=sum(attacked[u] == attacked[v] == attacked[z] != attacked[w]
                                   for u, v, z, w in paths),
                         clean=pre.count("C"), overall=post.count("C"), target=len(after[m]))
            for key, value in check.items():
                if r[key] != value:
                    raise ValueError(f"replay mismatch {panel} {seed} {m} {key}")
            r.update(pretarget=len(before), target_drop=len(before)-len(after[m]))
        for m in METHODS:
            r = rows[seed, m]
            r.update(common=len(common), common_loss=len(common-after[m]))
            yield dict(panel=panel, seed=seed, method=m, **{k: r[k] for k in (
                "goals", "pretarget", "target", "target_drop", "common", "common_loss")})
    if seen != set(PANELS[panel]):
        raise ValueError(f"incomplete replay {panel}")


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="also recover common-correct losses")
    args = parser.parse_args()
    paired, summary, runs, retention = [], [], [], []
    for panel in PANELS:
        rows = load(panel)
        for pair in contrasts(panel, rows, DEN):
            paired.append(pair)
            for m in METHODS:
                summary.append(dict(panel=panel, method=m, metric=pair["metric"], runs=pair["runs"],
                                    numerator=pair[m+"_num"], denominator=pair["denominator"],
                                    percent=pair[m+"_pct"]))
        if args.replay:
            print(f"Replaying {panel}", flush=True)
            runs.extend(replay(panel, rows))
            retention.extend(contrasts(panel, rows, TARGET_DEN))
    OUT.mkdir(exist_ok=True)
    write("summary", summary)
    write("paired", paired)
    if args.replay:
        write("runs", runs)
        write("retention", retention)


if __name__ == "__main__":
    main()
