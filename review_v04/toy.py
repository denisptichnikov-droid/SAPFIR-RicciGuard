"""Recheck the 40% cut comparison of 05783fa with the v0.4 SciPy W1 solver.

Run python -m review_v04.toy from the repository root. This check covers
edge rankings and cut curves only. No hierarchical Leiden fit is needed.
"""
import csv
from pathlib import Path
import random

import networkx as nx
import numpy as np

from multi_metrics import evaluate
from multi_summary import boot, calc
from multiscale import multiscale

OUT = Path(__file__).resolve().parents[1] / "results" / "review_v04"
METHODS = ("t16", "nonlazy8", "betweenness")
METRICS = ("auc_bridge", "auc_xtrue", "grid_original", "grid_min", "all_linear", "all_step")
BUDGET = 0.4


def graph(seed, cross):
    """Preserve the random draw order of toy_check.make_group and review_checks.build."""
    rng = random.Random(seed)
    g = nx.Graph()
    topics = []
    for i in range(20):
        topic = []
        for paragraph in range(2):
            hub = f"g{i}_p{paragraph}"
            leaves = [f"{hub}_{j}" for j in range(rng.randint(4, 6))]
            g.add_edges_from(((hub, v) for v in leaves), kind="true")
            for _ in range(rng.randint(1, 3)):
                g.add_edge(*rng.sample(leaves, 2), kind="true")
            topic.extend([hub, *leaves])
        g.add_edge(f"g{i}_p0_0", f"g{i}_p1", kind="bridge")
        topics.append(topic)

    # False links originate once per topic 0..9. Genuine cross-topic links
    # use a separate random stream and exclude already present pairs.
    for i in range(10):
        j = rng.choice([j for j in range(20) if j != i])
        g.add_edge(rng.choice(topics[i]), rng.choice(topics[j]), kind="false")
    rng = random.Random(1000 + seed)
    while cross:
        i, j = rng.sample(range(20), 2)
        u, v = rng.choice(topics[i]), rng.choice(topics[j])
        if not g.has_edge(u, v):
            g.add_edge(u, v, kind="xtrue")
            cross -= 1
    # Numeric order now agrees with the original lexicographic ID tie-break.
    return nx.convert_node_labels_to_integers(g, ordering="sorted")


def auc(scores, positives, negatives):
    """Use raw suspicion scores for AUC, not the deterministic cut order."""
    if not negatives:
        return None
    gaps = [scores[p] - scores[n] for p in positives for n in negatives]
    return sum((x > 0) + 0.5 * (x == 0) for x in gaps) / len(gaps)


def at_budget(points, *, original=False):
    # Original review_checks.at_equal_cut sorts (damage, survival) pairs.
    # At equal x this leaves the largest y last for np.interp.
    if original:
        points = sorted(points)
    else:
        best = {}
        for x, y in points:
            best[x] = min(best.get(x, 1.0), y)
        points = sorted(best.items())
    x, y = zip(*points)
    if not x[0] <= BUDGET <= x[-1]:
        raise ValueError("40% lies outside the sampled range")
    return float(np.interp(BUDGET, x, y))


def measure(g, method, scores):
    edges = {tuple(sorted(e)): kind for e, kind in nx.get_edge_attributes(g, "kind").items()}
    inserted = [e for e in edges if edges[e] == "false"]
    supports = [e for e in edges if edges[e] == "bridge"]
    genuine = [e for e in edges if edges[e] == "xtrue"]

    # Larger W1 means lower curvature. Round curvature to 7 places, but
    # use unrounded betweenness. Pass integer ranks to preserve this exact
    # ordering through evaluate(), which normally rounds to 12 places.
    if method == "betweenness":
        order = sorted(scores, key=lambda e: (-scores[e], e))
    else:
        order = sorted(scores, key=lambda e: (round(1 - scores[e], 7), e))
    ranks = {e: i for i, e in enumerate(reversed(order))}
    _, _, curve = evaluate(g, ranks, inserted, supports, len(g))
    points = {k: (broken / len(supports), inside / len(inserted))
              for k, inside, broken in curve}
    minimum = min(points)
    coarse = [points[max(k, minimum)] for k in range(10, 71, 2)]
    return dict(components=minimum, insertions=len(inserted),
                auc_bridge=auc(scores, inserted, supports),
                auc_xtrue=auc(scores, inserted, genuine),
                grid_original=at_budget(coarse, original=True),
                grid_min=at_budget(coarse), all_linear=at_budget(points.values()),
                all_step=min(y for x, y in points.values() if x <= BUDGET))


def summarize(rows, cross):
    groups = {m: [r for r in rows if r["cross"] == cross and r["method"] == m]
              for m in METHODS}
    assert all([r["seed"] for r in group] == list(range(20)) for group in groups.values())
    weights = boot(20)
    for metric in METRICS:
        if metric == "auc_xtrue" and not cross:
            continue
        scale = 1 if metric.startswith("auc_") else 100
        ref = [r[metric] for r in groups["betweenness"]]
        for method, group in groups.items():
            result = calc([r[metric] for r in group], ref, weights, scale=scale)
            yield dict(cross=cross, method=method, metric=metric, graphs=len(group),
                       unit="auc" if scale == 1 else "percent", reference="betweenness",
                       **{k: round(float(result[k]), 8) for k in
                          ("value", "value_lo", "value_hi", "delta", "lo", "hi")})


def write(filename, rows):
    with (OUT / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = []
    for cross in (0, 10):
        for seed in range(20):
            g = graph(seed, cross)
            scores = multiscale(g)
            scores["betweenness"] = {tuple(sorted(e)): s
                                     for e, s in nx.edge_betweenness_centrality(g).items()}
            for name in METHODS:
                rows.append(dict(cross=cross, seed=seed, method=name,
                                 **measure(g, name, scores[name])))
    summary = [row for cross in (0, 10) for row in summarize(rows, cross)]
    OUT.mkdir(parents=True, exist_ok=True)
    write("toy_graphs.csv", rows)
    write("toy_summary.csv", summary)


if __name__ == "__main__":
    main()
