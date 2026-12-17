"""Audit the prefilter from 05783fa with paired controls on the v0.4.0 graphs.

Run python -m review_v04.prefilter from the repository root. The two score
choices are exploratory. Use all four nonzero removal rates from the commit.
"""
import csv
from collections import defaultdict
from statistics import mean

import networkx as nx

import external as ex
import multi_run as mr
import ricciguard as rg
from multi_summary import boot, calc


OUT = ex.OUT.parent / "review_v04"
RATES = (0.02, 0.05, 0.10, 0.15)
METHODS = {"twowiki": "flow", "geo": "t16"}
COUNTS = ("leiden", "hybrid", "matched_k", "components", "strict")


def evaluate(dataset, method):
    facts, queries = (ex.wiki if dataset == "twowiki" else ex.geo)()
    options = ex.choices(facts, queries)
    for seed, g, h, inserted, _, targets, predict, info in mr.chain_cases(dataset):
        # chain_cases exposes predictions but not the facts for strict removal.
        clean, questions, ids, edits = ex.instance(facts, queries, options, seed)
        assert ids == targets and edits == info["edits"]
        for edited, graph in ((False, g), (True, h)):
            triples = clean + edits if edited else clean
            indices = targets if edited else range(len(questions))
            base = rg.leiden(graph.copy(), seed)
            before = predict(base, edited)
            assert before == ex.statuses(triples, questions, base)
            scores = ex.lengths(graph) if method == "flow" else mr.scaled(graph)[method]
            # The original prefilter compares raw scores. rg.cut rounds to 12 places.
            order = sorted(scores, key=lambda e: (-scores[e], e))
            rounded = sorted(scores, key=lambda e: (-round(scores[e], 12), e))
            for q in RATES:
                n = round(q * graph.number_of_edges())
                removed = set(order[:n])
                reduced = graph.copy()
                reduced.remove_edges_from(order[:n])
                hybrid = rg.leiden(reduced, seed)
                k = len(set(hybrid.values()))
                matched = rg.cut(graph, scores, k)
                assert len(set(matched.values())) == k
                components = {v: min(c) for c in nx.connected_components(reduced) for v in c}

                # The published rule restores all internal facts. The strict
                # control uses the same labels and explicitly excludes removed edges.
                kept = [(u, r, v) for u, r, v in triples if reduced.has_edge(u, v)]
                answers = dict(
                    leiden=before,
                    hybrid=predict(hybrid, edited),
                    matched_k=predict(matched, edited),
                    components=predict(components, edited),
                    strict=ex.statuses(kept, questions, hybrid),
                )
                correct = {name: sum(s[i] == "C" for i in indices) for name, s in answers.items()}
                yield dict(
                    dataset=dataset, method=method, q=q,
                    scope="edited_targets" if edited else "clean_all", seed=seed,
                    n=len(indices), k_leiden=len(set(base.values())), k_hybrid=k,
                    k_components=len(set(components.values())), removed=n,
                    removed_inside=sum(hybrid[u] == hybrid[v] for u, v in removed),
                    removed_changed_by_rounding=len(removed.difference(rounded[:n])),
                    inserted=len(inserted) if edited else 0,
                    inserted_removed=len(removed & inserted) if edited else 0,
                    inserted_inside=sum(hybrid[u] == hybrid[v] for u, v in inserted) if edited else 0,
                    **correct,
                )


def summarize(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[r["dataset"], r["method"], r["q"], r["scope"]].append(r)
    for (dataset, method, q, scope), rows in groups.items():
        assert [r["seed"] for r in rows] == list(ex.SEEDS)
        summary = dict(dataset=dataset, method=method, q=q, scope=scope, runs=len(rows))
        for field in ("k_leiden", "k_hybrid", "k_components"):
            summary["mean_" + field] = mean(r[field] for r in rows)
        for field in ("n", "removed", "removed_inside", "removed_changed_by_rounding",
                      "inserted", "inserted_removed", "inserted_inside", *COUNTS):
            summary[field] = sum(r[field] for r in rows)
        for name in COUNTS:
            summary[name + "_pct"] = round(100 * summary[name] / summary["n"], 6)

        # Paired percentile bootstrap over seeds on the fixed graph. Each
        # contrast is first method minus second method in percentage points.
        weights = boot(len(rows))
        for left, right in (("hybrid", "leiden"), ("hybrid", "matched_k"), ("strict", "hybrid")):
            stats = calc([r[left] for r in rows], [r[right] for r in rows],
                         weights, [r["n"] for r in rows])
            for field in ("delta", "lo", "hi"):
                summary[f"{left}_minus_{right}_{field}_pp"] = round(float(stats[field]), 6)
        yield summary


def main():
    rows = [r for dataset, method in METHODS.items() for r in evaluate(dataset, method)]
    OUT.mkdir(exist_ok=True, parents=True)
    for name, data in (("runs", rows), ("summary", list(summarize(rows)))):
        path = OUT / f"prefilter_{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(path.relative_to(ex.ROOT), len(data), "rows")


if __name__ == "__main__":
    main()
