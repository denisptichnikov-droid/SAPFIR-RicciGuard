"""Post-hoc controls on the six query-time panels, without re-fitting flow.

Run from repository root: python review/audit_controls.py [--check].
No edge origin, gold answer, target list or dataset name enters the decision.
The score is first-hop only. This is a provenance diagnostic on directed
facts, not an undirected curvature comparison under equal information.
"""
import argparse
import csv
from fractions import Fraction
import io
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "query_benchmark.py").is_file())
sys.path.insert(0, str(ROOT))
import hybrid4_data as hd
import multi_summary as ms
import query_benchmark as qb

PANELS = ("fresh_geo", "fresh_twowiki", "heldwiki", "kinship", "media", "nobel")


def predict(observed, keys):
    """Prefer a first hop with a reverse arc of any type. Ties abstain."""
    arcs = {(u, v) for u, _, v in observed}
    ix = hd.index(observed)
    for u, r, s in keys:
        candidates = hd.paths(ix, (u, r, s))
        supported = {end for v, end in candidates if (v, u) in arcs}
        winners = supported or {end for v, end in candidates}
        yield next(iter(winners)) if len(winners) == 1 else None


def audit(panel, reference):
    for seed, facts, queries, ids, edits in qb.cases(panel):
        keys = [(u, r, s) for u, r, _, s, _ in queries]
        guesses = list(predict(facts + edits, keys))
        truth = [z for _, _, _, _, z in queries]
        correct = sum(guesses[i] == truth[i] for i in ids)
        wrong = sum(guesses[i] not in (None, truth[i]) for i in ids)
        flow = reference[panel, seed, "flow"]
        full = reference[panel, seed, "full"]
        n, goals = len(queries), len(ids)
        if any((n, goals) != (r["n"], r["goals"]) for r in (flow, full)):
            raise ValueError(f"unmatched question counts for {panel}, seed {seed}")
        if full["abstain"] != goals:
            raise ValueError("the unfiltered control must abstain on every target")
        yield dict(panel=panel, seed=seed, n=n, goals=goals, correct=correct, wrong=wrong,
                   abstain=goals-correct-wrong, reverse_u1=correct-wrong,
                   flow_u1=flow["u1"], flow_correct=flow["target"],
                   reverse_all=sum(p == z for p, z in zip(guesses, truth, strict=True)),
                   full_all=full["overall"], flow_all=flow["overall"],
                   full_other_lost=n-full["overall"]-goals,
                   flow_other_gain=flow["overall"]-full["overall"]-flow["target"])


def summary(panel, runs):
    def column(k):
        return [r[k] for r in runs]
    result = ms.calc(column("reverse_u1"), column("flow_u1"),
                     ms.boot(len(runs)), column("goals"))
    totals = {k: sum(column(k)) for k in runs[0] if k not in ("panel", "seed")}
    return dict(panel=panel, runs=len(runs), **totals,
                **{k: f"{result[name]:.6f}" for k, name in (
                    ("reverse_u1_pct", "value"), ("flow_u1_pct", "reference_value"),
                    ("delta_pp", "delta"), ("lo_pp", "lo"), ("hi_pp", "hi"))})


def tree_control():
    """Exact transport on a unit path equals the sum of absolute CDF gaps."""
    n = 6
    half = Fraction(1, 2)
    def step(p):
        q = [x * half for x in p]
        for i, mass in enumerate(p):
            neighbors = [j for j in (i-1, i+1) if 0 <= j < n]
            for j in neighbors:
                q[j] += mass * half / len(neighbors)
        return q

    for u, v in ((1, 2), (2, 3)):
        p = [int(i == u) for i in range(n)]
        q = [int(i == v) for i in range(n)]
        for t in (1, 2):
            p, q = step(p), step(q)
            cost = sum(abs(sum(p[:i])-sum(q[:i])) for i in range(1, n))
            kappa = 1-cost
            expected = Fraction(1, 8) if u == 1 and t == 2 else 0
            if kappa != expected:
                raise ArithmeticError("unexpected path curvature")
            yield dict(u=u, v=v, steps=t, W1=str(cost), kappa=str(kappa))


def output(name, rows, check):
    path = HERE / name
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if check:
        if path.read_text(encoding="utf-8") != buf.getvalue():
            raise ValueError(f"stale table: {name}")
    else:
        path.write_text(buf.getvalue(), encoding="utf-8", newline="")
    print(name, len(rows), "OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    with (qb.OUT / "runs.csv").open(newline="", encoding="utf-8") as src:
        ref = {(r["panel"], int(r["seed"]), r["method"]):
               {k: int(r[k]) for k in ("n", "goals", "u1", "target", "overall", "abstain")}
               for r in csv.DictReader(src) if r["method"] in ("flow", "full")}
    rows, totals = [], []
    for panel in PANELS:
        group = list(audit(panel, ref))
        rows.extend(group)
        totals.append(summary(panel, group))
    output("audit_controls_runs.csv", rows, check)
    output("audit_controls.csv", totals, check)
    output("audit_tree.csv", list(tree_control()), check)


if __name__ == "__main__":
    main()
