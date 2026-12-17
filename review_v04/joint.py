"""Compare a prefilter with cuts on the same edited graph, seed and edge scores.

Run python -m review_v04.joint from the repository root. All predictions
retain the original internal facts, exactly as in prefilter/prefilter.py.
"""
import csv
from collections import defaultdict
from statistics import mean

import external as ex
import multi_run as mr
import ricciguard as rg
from multi_summary import boot, calc
from review_v04.prefilter import METHODS, OUT, RATES


METRICS = ("target", "joint", "other", "all")


def flags(labels, questions, targets, edits, statuses):
    """Keep ordered per-question flags; never deduplicate shared support edges."""
    if len(statuses) != len(questions) or len(set(targets)) != len(targets):
        raise ValueError("Expected one status per question and distinct target indices")
    correct = tuple(s == "C" for s in statuses)
    target_ids = set(targets)
    kept, cut = [], []
    for i, (src, relation, dest) in zip(targets, edits, strict=True):
        u, r, v, _, z = questions[i]
        if (src, relation) != (u, r) or dest == v:
            raise ValueError("Mismatched target and competing first step")
        kept.append(labels[u] == labels[v] == labels[z])
        cut.append(labels[u] != labels[dest])
    return dict(target=tuple(correct[i] for i in targets),
                joint=tuple(a and b for a, b in zip(kept, cut, strict=True)),
                other=tuple(ok for i, ok in enumerate(correct) if i not in target_ids),
                all=correct, status=tuple(statuses[i] for i in targets),
                kept=kept, cut=cut)


def differences(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def paired_counts(hybrid, reference):
    """Count disagreements even when aggregate success counts are identical."""
    totals = {}
    for metric in METRICS:
        x, y = hybrid[metric], reference[metric]
        totals[metric + "_n"] = len(x)
        totals[metric + "_hybrid"] = sum(x)
        totals[metric + "_ref"] = sum(y)
        totals[metric + "_disagree"] = differences(x, y)
    totals["target_status_disagree"] = differences(hybrid["status"], reference["status"])
    for name, result in (("hybrid", hybrid), ("ref", reference)):
        totals[name + "_kept"] = sum(result["kept"])
        totals[name + "_cut"] = sum(result["cut"])
        totals[name + "_target_joint_disagree"] = differences(result["target"], result["joint"])
    return totals


def evaluate(dataset, method):
    facts, queries = (ex.wiki if dataset == "twowiki" else ex.geo)()
    options = ex.choices(facts, queries)
    for seed, original, graph, _, _, targets, predict, info in mr.chain_cases(dataset):
        _, questions, ids, edits = ex.instance(facts, queries, options, seed)
        assert ids == targets and edits == info["edits"]
        scores = ex.lengths(graph) if method == "flow" else mr.scaled(graph)[method]
        order = sorted(scores, key=lambda e: (-scores[e], e))
        # rg.cut rounds to 12 decimals. Unique integer ranks also let us
        # replay the raw prefilter order without changing its tie breaks.
        ranks = {e: -i for i, e in enumerate(order)}
        leiden = rg.leiden(graph, seed)
        fixed_k = len(set(leiden.values()))
        fixed = rg.cut(graph, scores, fixed_k)
        # All cuts operate on the edited graph. Only the source of K varies.
        clean_k = len(set(rg.leiden(original, seed).values()))
        controls = {"leiden": leiden, "fixed_k": fixed,
                    "clean_k": rg.cut(graph, scores, clean_k)}
        if dataset == "twowiki":
            controls["k402"] = rg.cut(graph, scores, 402)

        def assess(labels):
            return flags(labels, questions, targets, edits, predict(labels, True))

        for q in RATES:
            reduced = graph.copy()
            reduced.remove_edges_from(order[:round(q * len(order))])
            labels = rg.leiden(reduced, seed)
            k = len(set(labels.values()))
            hybrid = assess(labels)
            controls["matched_k"] = rg.cut(graph, scores, k)
            controls["matched_raw"] = rg.cut(graph, ranks, k)
            for name, control in controls.items():
                k_ref = len(set(control.values()))
                if name.startswith("matched_"):
                    assert k_ref == k
                yield dict(dataset=dataset, method=method, q=q, reference=name,
                           seed=seed, k_hybrid=k, k_ref=k_ref,
                           **paired_counts(hybrid, assess(control)))


def summarize(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[r["dataset"], r["method"], r["q"], r["reference"]].append(r)
    for (dataset, method, q, ref), rows in groups.items():
        assert [r["seed"] for r in rows] == list(ex.SEEDS)
        weights = boot(len(rows))
        summary = dict(dataset=dataset, method=method, q=q, reference=ref, seeds=len(rows),
                       mean_k_hybrid=mean(r["k_hybrid"] for r in rows),
                       mean_k_ref=mean(r["k_ref"] for r in rows))
        for field in rows[0]:
            if field not in ("dataset", "method", "q", "reference", "seed", "k_hybrid", "k_ref"):
                summary[field] = sum(r[field] for r in rows)
        for metric in METRICS:
            x = [r[metric + "_hybrid"] for r in rows]
            y = [r[metric + "_ref"] for r in rows]
            den = [r[metric + "_n"] for r in rows]
            stats = calc(x, y, weights, den)
            for key, field in (("value", "hybrid_pct"), ("reference_value", "ref_pct"),
                               ("delta", "delta_pp"), ("lo", "lo_pp"), ("hi", "hi_pp")):
                summary[f"{metric}_{field}"] = round(float(stats[key]), 6)
        yield summary


def main():
    rows = [r for dataset, method in METHODS.items() for r in evaluate(dataset, method)]
    OUT.mkdir(exist_ok=True, parents=True)
    for name, data in (("runs", rows), ("summary", list(summarize(rows)))):
        path = OUT / f"joint_{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(path.relative_to(ex.ROOT), len(data), "rows")


if __name__ == "__main__":
    main()
