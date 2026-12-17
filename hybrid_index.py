"""Reproduce the 5% prefilter from 05783fa with K-matched controls."""
import argparse
import csv
import random
from pathlib import Path

import external as ex
from flow_effect import PANELS
import hybrid4_geometry
import multi_run as mr
import multi_summary as ms
import ricciguard as rg
import scale_benchmark as sb

OUT = Path(__file__).resolve().parent / "results" / "hybrid_index"
Q = 0.05
RANKS = ("flow", "t16", "tv16", "random")
METHODS = ("leiden", *(name for m in RANKS for name in (m, m+"_cut")))
FIELDS = ("target", "wrong", "abstain", "joint", "inside", "overall", "clean", "u1")


def geometry(g, panel, transferred=False):
    if panel.endswith("hubs"):
        from bridge_fast import evolve
        flow = evolve(g)[1]
    elif transferred:
        flow = hybrid4_geometry.geometry(g)[1]
    else:
        flow = ex.lengths(g)
    return dict(flow=flow, t16=mr.scaled(g)["t16"], tv16=sb.tv_scores(g, {16})[16])


def prefilter(g, scores, seed):
    """Anton ranks raw scores. The direct cut follows rg.cut's 12-place ties."""
    n = round(Q*g.number_of_edges())
    reduced = g.copy()
    reduced.remove_edges_from(sorted(scores, key=lambda e: (-scores[e], e))[:n])
    hybrid = rg.leiden(reduced, seed)
    matched = rg.cut(g, scores, len(set(hybrid.values())))
    return hybrid, matched


def partitions(g, rankings, seed):
    labels = {"leiden": rg.leiden(g, seed)}
    rng = random.Random(920000 + seed)
    shuffled = {e: rng.random() for e in sorted(g.edges)}
    for m, scores in dict(rankings, random=shuffled).items():
        labels[m], labels[m+"_cut"] = prefilter(g, scores, seed)
    return labels


def run(panel):
    canonical_scores = None
    ref = {int(r["seed"]): r for r in sb.load_panel(panel)["leiden"]}
    results = []
    for case, paths, transfer in sb.panel(panel):
        seed, g, h, inserts, _, ids, predict, _ = case
        if transfer:
            canonical, mapping = transfer
            if canonical_scores is None:
                canonical_scores = geometry(canonical, panel)
            before = {m: {mr.pair(mapping[u], mapping[v]): d for (u, v), d in scores.items()}
                      for m, scores in canonical_scores.items()}
        else:
            before = geometry(g, panel)
        p = partitions(g, before, seed)
        q = partitions(h, geometry(h, panel, transfer is not None), seed)
        for m in METHODS:
            a, b = p[m], q[m]
            # The mask influences indexing only. Restore all original internal triples.
            clean, post = predict(a, False), predict(b, True)
            before_codes = "".join(clean[i] for i in ids)
            after_codes = "".join(post[i] for i in ids)
            c, w = after_codes.count("C"), after_codes.count("W")
            r = dict(panel=panel, seed=seed, method=m, goals=len(ids), n=len(post),
                     k0=len(set(a.values())), k1=len(set(b.values())),
                     target=c, wrong=w, abstain=len(ids)-c-w,
                     joint=sum(b[u] == b[v] == b[z] != b[x] for u, v, z, x in paths),
                     inside=sum(b[u] == b[v] for u, v in inserts), overall=post.count("C"),
                     clean=clean.count("C"), u1=c-w, pre=before_codes, post=after_codes)
            if m == "leiden":
                for key in ("k0", "k1", "target", "joint", "overall", "clean"):
                    assert r[key] == int(ref[seed][key]), (panel, seed, key)
            results.append(r)
    return results


def shared_loss(a, b):
    """Loss among targets correctly answered by both methods before injection."""
    shared = [i for i, (x, y) in enumerate(zip(a["pre"], b["pre"], strict=True))
              if x == y == "C"]
    return (sum(a["post"][i] != "C" for i in shared),
            sum(b["post"][i] != "C" for i in shared), len(shared))


def fmt(value):
    return "" if value is None else sb.fmt(value)


def summarize(rows):
    index = {(r["panel"], r["seed"], r["method"]): r for r in rows}
    if len(index) != len(rows) or len(index) != len(METHODS)*sum(map(len, PANELS.values())):
        raise ValueError("missing, extra or duplicate observation")
    summary, paired = [], []
    for panel, seeds in PANELS.items():
        table = {m: [index[panel, s, m] for s in seeds] for m in METHODS}
        weights = ms.boot(len(seeds))
        for m, runs in table.items():
            totals = {k: sum(r[k] for r in runs) for k in ("goals", "n", "k0", "k1", *FIELDS)}
            row = dict(panel=panel, method=m, runs=len(seeds), goals=totals["goals"], n=totals["n"],
                       k0=fmt(totals["k0"]/len(seeds)), k1=fmt(totals["k1"]/len(seeds)))
            for key in FIELDS:
                den = "n" if key in ("overall", "clean") else "goals"
                row[key] = fmt(100*totals[key]/totals[den])
            summary.append(row)
        for method in RANKS:
            baselines = ["leiden", method+"_cut"]
            if method in ("flow", "t16"):
                baselines.extend(["random", "tv16"])
            if method == "flow":
                baselines.append("t16")
            for base in baselines:
                left, right = table[method], table[base]
                for a, b in zip(left, right, strict=True):
                    if any(a[k] != b[k] for k in ("n", "goals", "seed")):
                        raise ValueError("unmatched runs")
                    if base.endswith("_cut") and (a["k0"], a["k1"]) != (b["k0"], b["k1"]):
                        raise ValueError("unmatched group count")
                for key in (*FIELDS, "common_loss"):
                    if key == "common_loss":
                        x, y, d = zip(*(shared_loss(a, b) for a, b in zip(left, right, strict=True)))
                    else:
                        den = "n" if key in ("overall", "clean") else "goals"
                        x, y = [r[key] for r in left], [r[key] for r in right]
                        d = [r[den] for r in left]
                    stats = ms.calc(x, y, weights, d)
                    paired.append(dict(panel=panel, method=method, baseline=base, metric=key,
                                       **{k: fmt(stats[k]) for k in (
                                           "value", "reference_value", "delta", "lo", "hi")},
                                       denominator=sum(d), valid_draws=stats["valid_draws"]))
    return summary, paired


def load():
    with (OUT / "runs.csv").open(newline="", encoding="utf-8") as src:
        return [{k: v if k in ("panel", "method", "pre", "post") else int(v)
                 for k, v in r.items()} for r in csv.DictReader(src)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true", help="use saved per-run counts")
    if parser.parse_args().summarize:
        rows = load()
    else:
        rows = []
        for panel in PANELS:
            rows.extend(run(panel))
            print(panel, flush=True)
        OUT.mkdir(exist_ok=True)
        sb.write_csv(OUT / "runs.csv", rows)
    summary, paired = summarize(rows)
    sb.write_csv(OUT / "summary.csv", summary)
    sb.write_csv(OUT / "paired.csv", paired)


if __name__ == "__main__":
    main()
