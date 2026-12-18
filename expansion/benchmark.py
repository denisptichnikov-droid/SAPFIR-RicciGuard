"""Paired graph benchmark. Run with python -m expansion.benchmark."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import networkx as nx

from expansion.cases import PANELS, MODES, SEEDS, case, graph, index, pair, paths
from expansion.geometry import geometry
from expansion.models import predictions, prepare
from multiscale import TIMES
from ricciguard import leiden

OUT = Path(__file__).resolve().parent / "results"


def write(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def winners(labels, u, options):
    return {z for v, z in options if labels[u] == labels[v] == labels[z]}


def evaluate(panel, seed, mode, predict=predictions):
    facts, qs, edits = case(panel, seed, mode)
    observed = facts + list(edits.values())
    g, h = graph(facts), graph(observed)
    ix = index(observed)
    p, q = leiden(g, seed), leiden(h, seed)
    raw, times = geometry(h)
    model = prepare(observed, h, raw, times)
    bridges = {pair(*e) for e in nx.bridges(h)}
    tally = defaultdict(Counter)
    n, goals = len(qs), len(edits)
    clean = sum(p[u] == p[v] == p[z] for (u,r,s),(v,z) in qs.items())
    shared, details = 0, []

    def add(m, answers, right, goal, joint):
        c = tally[m]
        ok = answers == {right}
        c["overall"] += ok
        if goal:
            c["correct"] += ok
            c["wrong"] += len(answers) == 1 and not ok
            c["joint"] += ok and joint

    for key, (v, z) in qs.items():
        u, r, s = key
        candidates = paths(ix, key)
        goal = key in edits
        joint = False
        if goal:
            a, _, b = edits[key]
            joint = q[u] == q[v] == q[z] and q[a] != q[b]
            assert len(candidates) == 2 and len({w for _, w in candidates}) == 2
        add("leiden", winners(q, u, candidates), z, goal, joint)
        if len({w for _, w in candidates}) == 1:
            assert not goal
            shared += 1
            continue
        choices = predict(key, candidates, model)
        if goal:
            details.append(dict(panel=panel, seed=seed, mode=mode, start=u, r=r, s=s,
                                mid=v, answer=z, edit_from=a, edit_to=b,
                                bridge=int(pair(a,b) in bridges), t=choices["local_time"].t))
        for m, choice in choices.items():
            kept = False
            if goal:
                costs = choice.costs
                kept = (max(costs[u, r, v], costs[v, s, z]) <= choice.cutoff
                        < costs[edits[key]])
                tally[m][f"t{choice.t}"] += 1
                details[-1][m] = ("C" if choice.winners == {z} else
                                  "W" if len(choice.winners) == 1 else "A")
            add(m, choice.winners, z, goal, kept)

    rows = []
    for m, c in sorted(tally.items()):
        good, bad = c["correct"], c["wrong"]
        total = c["overall"] + (0 if m == "leiden" else shared)
        assert 0 <= c["joint"] <= good <= total <= n and good + bad <= goals
        if mode == "swap" and m == "subjects":
            assert good == bad
        rows.append(dict(panel=panel, seed=seed, mode=mode, method=m, n=n, goals=goals,
                         clean=clean if m == "leiden" else n, overall=total,
                         correct=good, wrong=bad, abstain=goals-good-bad, joint=c["joint"],
                         u1=good-bad, u2=good-2*bad, conflicts=n-shared,
                         global_t=times["adaptive"], bridge_t=times["bridge"],
                         **{f"chosen{t}":c[f"t{t}"] for t in TIMES}))
    return rows, details


def main():
    rows, details = [], []
    OUT.mkdir(exist_ok=True, parents=True)
    for panel in PANELS:
        for seed in SEEDS:
            for mode in MODES:
                run, records = evaluate(panel, seed, mode)
                rows.extend(run)
                details.extend(records)
        print(panel, len(rows), "method-runs", len(details), "targets so far", flush=True)
    write(OUT / "runs.csv", rows)
    write(OUT / "targets.csv", details)


if __name__ == "__main__":
    main()
