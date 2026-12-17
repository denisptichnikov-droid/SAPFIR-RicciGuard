"""Fixed-K comparison on the paired Microsoft GraphRAG fixture, no text or LLM."""
import csv
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.stats import rankdata

import graphrag_surgery as gs
import multi_run as mr
import multi_summary as ms
import ricciguard as rg
from entanglement import GaussianGraph

OUT = Path(__file__).resolve().parent / "results" / "entropy"
MU = 1.0
DIRECT = ("t16", "resistance", "short", "delta", "share", "hybrid")
CONTROLS = ("t16_no_bridges", "share_no_bridges", "detour_no_bridges",
            "t16_resistance", "t16_short", "t16_delta")
FILTERS = ("t16", "share", "hybrid")
METHODS = ("leiden", *DIRECT, *CONTROLS, *(m + suffix for m in FILTERS
           for suffix in ("_pre", "_matched")), "t16_at_hybrid_k")


def ranks(scores, edges):
    return rankdata([round(scores[e], 12) for e in edges], method="average")


def score_graph(g, seed, field, t16):
    """No access to the original graph, provenance, questions or edit labels."""
    leiden = rg.leiden(g, seed)
    scores = field.edge_scores(leiden)
    scores["t16"] = t16
    edges = sorted(t16)
    base = ranks(t16, edges)
    for secondary in ("share", "resistance", "short", "delta"):
        blend = (base + ranks(scores[secondary], edges)) / 2
        name = "hybrid" if secondary == "share" else "t16_" + secondary
        scores[name] = dict(zip(edges, blend.tolist()))
    bridges = {mr.pair(u, v) for u, v in nx.bridges(g)}
    for name in ("t16", "share"):
        values = scores[name]
        penalty = 1 + max(values.values()) - min(values.values())
        scores[name + "_no_bridges"] = {e: values[e] - penalty if e in bridges
                                        else values[e] for e in edges}
    # A purely combinatorial alternative to the Gaussian endpoint score.
    h = g.copy()
    detour = {}
    for e in edges:
        if e in bridges:
            detour[e] = 0
        else:
            h.remove_edge(*e)
            detour[e] = nx.shortest_path_length(h, *e)
            h.add_edge(*e)
    scores["detour_no_bridges"] = detour
    return leiden, scores


def partitions(g, seed, leiden, scores):
    out = {"leiden": leiden}
    k = len(set(leiden.values()))
    for name in (*DIRECT, *CONTROLS):
        values = scores[name]
        out[name] = rg.cut(g, values, k)
        if name in FILTERS:
            # Follow graphrag_surgery for t16. Round MI scores to group
            # numerically indistinguishable bridges before breaking ties by ID.
            def order(e):
                value = values[e] if name == "t16" else round(values[e], 12)
                return -value, e
            h = g.copy()
            h.remove_edges_from(sorted(values, key=order)[:round(0.05 * len(values))])
            pre = rg.leiden(h, seed)
            out[name + "_pre"] = pre
            out[name + "_matched"] = rg.cut(g, values, len(set(pre.values())))
    out["t16_at_hybrid_k"] = rg.cut(g, scores["t16"], len(set(out["hybrid_pre"].values())))
    return out


def detection(values, edits):
    """AUC vs untouched edges and expected hits at 5% with random tie breaks."""
    edges = sorted(values)
    rank = ranks(values, edges)
    positive = np.array([e in edits for e in edges])
    m, n = positive.sum(), len(edges)
    if m != len(edits) or not 0 < m < n:
        raise ValueError("edits must be a non-empty proper subset of scored edges")
    auc = (rank[positive].sum() - m * (m + 1) / 2) / (m * (n - m))
    count = round(0.05 * n)
    if not count:
        return auc, 0.0
    boundary = np.sort(rank)[-count]
    fraction = (count - (rank > boundary).sum()) / (rank == boundary).sum()
    hits = (rank[positive] > boundary).sum() + fraction * (rank[positive] == boundary).sum()
    return auc, hits


def text_unit_shifts(data):
    """Leave out each single text unit. Keep shared evidence and all vertices."""
    g, _, _, support = data
    labels = rg.leiden(g, gs.SEEDS[0])
    initial = GaussianGraph(g, MU).coupling(labels)
    for unit in sorted(set().union(*support.values())):
        unique = [e for e, ids in support.items() if ids == {unit}]
        h = g.copy()
        h.remove_edges_from(unique)
        after = GaussianGraph(h, MU).coupling(labels)
        yield dict(unit=unit, removed=len(unique), before=f"{initial:.12f}",
                   after=f"{after:.12f}", delta=f"{initial-after:.12f}")


def run():
    data = gs.graph_data()
    g = data[0]
    clean_field = GaussianGraph(g, MU)
    clean_t16 = mr.scaled(g)["t16"]
    rows, detection_rows = [], []
    for seed in gs.SEEDS:
        questions = gs.sample(data, seed)
        edits = {mr.pair(u, w) for u, _, _, w in questions}
        h = g.copy()
        h.add_edges_from(edits)
        h = rg.unit_graph(h)
        before = partitions(g, seed, *score_graph(g, seed, clean_field, clean_t16))
        leiden, scores = score_graph(h, seed, GaussianGraph(h, MU), mr.scaled(h)["t16"])
        after = partitions(h, seed, leiden, scores)
        for name in METHODS:
            rows.append(dict(seed=seed, method=name,
                             **gs.measure(questions, before[name], after[name])))
        bridges = {mr.pair(u, v) for u, v in nx.bridges(h)}
        if bridges & edits:
            raise ValueError("the fixture must add edges within components")
        for name in (*DIRECT, *CONTROLS):
            auc, hits = detection(scores[name], edits)
            core = {e: v for e, v in scores[name].items() if e not in bridges}
            conditional, _ = detection(core, edits)
            detection_rows.append(dict(seed=seed, method=name, auc=f"{auc:.9f}",
                                       auc_nonbridge=f"{conditional:.9f}",
                                       expected_hits_at_5pct=f"{hits:.9f}"))
        print(f"seed {seed} complete", flush=True)
    return rows, detection_rows


def summarize(rows):
    index = {(int(r["seed"]), r["method"]): r for r in rows}
    keys = {(s, m) for s in gs.SEEDS for m in METHODS}
    if set(index) != keys or len(rows) != len(index):
        raise ValueError("missing or duplicate paired rows")
    weights = ms.boot(len(gs.SEEDS))
    comparisons = [(m, "leiden") for m in (*DIRECT, *CONTROLS)]
    comparisons += [(m, "t16") for m in (*DIRECT, *CONTROLS) if m != "t16"]
    comparisons += [("delta", "short"), ("hybrid_pre", "t16_at_hybrid_k"),
                    ("hybrid_matched", "t16_at_hybrid_k")]
    for m in FILTERS:
        comparisons += [(m + "_pre", "leiden"), (m + "_pre", m + "_matched")]
    for m, ref in comparisons:
        for metric in gs.METRICS:
            x, y = [[int(index[s, a][metric]) for s in gs.SEEDS] for a in (m, ref)]
            is_k = metric.startswith("k")
            same_k = m in (*DIRECT, *CONTROLS) or ref.endswith(("_matched", "_at_hybrid_k"))
            if is_k and same_k and x != y:
                raise ValueError("unmatched community counts")
            r = ms.calc(x, y, weights, None if is_k else [gs.COUNT] * len(gs.SEEDS),
                        1 if is_k else 100)
            yield dict(method=m, baseline=ref, metric=metric,
                       **{k: f"{r[k]:.6f}" for k in
                          ("value", "reference_value", "delta", "lo", "hi")})


def summarize_detection(rows):
    """Paired differences in AUROC (unit scale) and recall (percentage points)."""
    index = {(int(r["seed"]), r["method"]): r for r in rows}
    keys = {(s, m) for s in gs.SEEDS for m in (*DIRECT, *CONTROLS)}
    if set(index) != keys or len(rows) != len(index):
        raise ValueError("missing or duplicate detection rows")
    weights = ms.boot(len(gs.SEEDS))
    pairs = [(m, "t16") for m in (*DIRECT, *CONTROLS) if m != "t16"]
    pairs += [("hybrid", "t16_resistance"), ("share_no_bridges", "detour_no_bridges"),
              ("share_no_bridges", "t16_no_bridges"), ("delta", "short")]
    for m, ref in pairs:
        for metric in ("auc", "auc_nonbridge", "expected_hits_at_5pct"):
            x, y = [[float(index[s, a][metric]) for s in gs.SEEDS] for a in (m, ref)]
            recall = metric == "expected_hits_at_5pct"
            r = ms.calc(x, y, weights, [gs.COUNT] * len(gs.SEEDS) if recall else None,
                        100 if recall else 1)
            yield dict(method=m, baseline=ref, metric="recall_at_5pct" if recall else metric,
                       **{k: f"{r[k]:.6f}" for k in
                          ("value", "reference_value", "delta", "lo", "hi")})


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    rows, scores = run()
    summary = list(summarize(rows))
    OUT.mkdir(exist_ok=True, parents=True)
    save("runs.csv", rows)
    save("detection.csv", scores)
    save("detection_summary.csv", list(summarize_detection(scores)))
    save("summary.csv", summary)
    save("text_units.csv", list(text_unit_shifts(gs.graph_data())))
