"""Exhaustive single-edge transfer on the 83 overlapping HotpotQA document graphs."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import networkx as nx

from green_guard import pair, scores
from multi_summary import boot, calc
import ricciguard as rg

ROOT = Path(__file__).resolve().parent
IDS = ROOT / "data/ms_hotpot/ids.txt"
OUT = ROOT / "results/green/hotpot.csv"
MS_BLOB = "4fec2a9486fb3384a4a49f1c55b8f922102a6e03"
GROUPS = ("all", "bridge", "nonbridge", "leaf_bridge", "internal_bridge")


def questions(source=None):
    docs = json.loads((ROOT / "data/hotpot/graphs.json").read_text(encoding="utf-8"))
    ids = IDS.read_text(encoding="ascii").splitlines()
    pool = set(ids)
    if source is not None:
        raw = source.read_bytes()
        if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != MS_BLOB:
            raise ValueError("use the pinned Microsoft CSV without edits")
        with source.open(encoding="utf-8-sig", newline="") as stream:
            pool = {r["question_id"] for r in csv.DictReader(stream)}
        if len(pool) != 5491:
            raise ValueError("unexpected upstream ID count")
    selected = [(8000 + i, d) for i, d in enumerate(docs) if d["id"] in pool]
    if len(set(ids)) != 83 or [d["id"] for _, d in selected] != ids:
        raise ValueError("question ID set or order differs from the benchmark selection")
    return selected


def prepare(seed, doc):
    # Keep the first supporting *position* fixed before the ID permutation.
    perm = list(range(len(doc["nodes"])))
    random.Random(seed).shuffle(perm)
    u, v = (perm[i] for i in doc["positive"])
    graph = nx.empty_graph(len(perm))
    graph.add_edges_from((perm[i], perm[j]) for i, j in doc["edges"])
    return rg.unit_graph(graph), u, v


def cases(g, u, v):
    component = nx.node_connected_component(g, u)
    for w in sorted(set(g) - {u, v} - set(g[u])):
        bridge = w not in component
        leaf = bridge and min(g.degree(u), g.degree(w)) == 0
        yield w, bridge, leaf, v in component


def first(values, edge):
    """Expected top-one hit for a uniformly random tie break."""
    best = max(values.values())
    return 1.0 / sum(x == best for x in values.values()) if values[edge] == best else 0.


def run():
    for seed, doc in questions():
        g, u, v = prepare(seed, doc)
        for w, bridge, leaf, feasible in cases(g, u, v):
            h = g.copy()
            h.add_edge(u, w)
            h = rg.unit_graph(h)
            # Only the observed graph goes into the scoring rule.
            raw = scores(h)
            leiden = rg.leiden(h, seed)
            k = len(set(leiden.values()))
            labels = {"leiden": leiden}
            labels.update({m: rg.cut(h, values, k) for m, values in raw.items()})
            outcome = {}
            for m, p in labels.items():
                if len(set(p.values())) != k:
                    raise ValueError("unmatched community count")
                together, separated = int(p[u] == p[v]), int(p[u] != p[w])
                joint = together * separated
                if joint and not feasible:
                    raise ValueError("both goals cannot hold on disconnected supports")
                top = None if m == "leiden" else first(raw[m], pair(u, w))
                outcome[m] = dict(top=top, post=together, cut=separated, joint=joint)
            groups = ("all", "bridge", "leaf_bridge" if leaf else "internal_bridge") if bridge else (
                "all", "nonbridge")
            yield seed, groups, feasible, outcome


def compare(by_question, method, baseline, metric, weights):
    def averages(m):
        return [mean(row[m][metric] for row in rows) for rows in by_question.values()]
    q = calc(averages(method), averages(baseline), weights)
    return [f"{q[key]:.6f}" for key in ("value", "delta", "lo", "hi")]


def summary(results):
    full, reachable = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for seed, groups, feasible, outcome in results:
        for group in groups:
            full[group][seed].append(outcome)
            if feasible:
                reachable[group][seed].append(outcome)
    for group in GROUPS:
        rows, possible = full[group], reachable[group]
        if not rows:
            continue
        weights = boot(len(rows))
        for method in next(iter(rows.values()))[0]:
            def macro(metric, panel=rows):
                return f"{100 * mean(mean(r[method][metric] for r in q) for q in panel.values()):.6f}"
            top = ([""] * 4 if method == "leiden" else
                   compare(rows, method, "re", "top", weights))
            joint = compare(rows, method, "leiden", "joint", weights)
            same = compare(rows, method, "re", "joint", weights)
            yield dict(group=group, method=method, questions=len(rows),
                       edits=sum(map(len, rows.values())), top1_pct=top[0],
                       top1_vs_re_pp=top[1], top1_vs_re_lo=top[2], top1_vs_re_hi=top[3],
                       together_pct=macro("post"), separated_pct=macro("cut"),
                       joint_pct=joint[0], joint_vs_leiden_pp=joint[1],
                       joint_vs_leiden_lo=joint[2], joint_vs_leiden_hi=joint[3],
                       joint_vs_re_pp=same[1], joint_vs_re_lo=same[2], joint_vs_re_hi=same[3],
                       reachable_questions=len(possible), reachable_edits=sum(map(len, possible.values())),
                       reachable_joint_pct=macro("joint", possible) if possible else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-source", type=Path, help="optionally check raw Microsoft CSV")
    args = parser.parse_args()
    if args.verify_source:
        questions(args.verify_source)
    table = list(summary(run()))
    OUT.parent.mkdir(exist_ok=True, parents=True)
    with OUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(f"{len(table)} rows written to {OUT.name}")
