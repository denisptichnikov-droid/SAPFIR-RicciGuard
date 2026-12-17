"""Audit the direct cut's tie handling against the hybrid's raw order.

From the project root run python review/tie_sensitivity.py. Only the direct
cut is changed. Each edited graph, score, hybrid and its group count are fixed.
The default scores match hybrid_index.py and may be cached under build/.
"""
import csv
from collections import Counter
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import hybrid_index as hi
import ricciguard as rg
import scale_benchmark as sb

PANELS = ("fresh_geo", "fresh_twowiki", "heldwiki", "kinship", "media", "nobel",
          "geo", "twowiki", "hubs", "fresh_hubs")


def audit(panel, published):
    summary = {method: Counter() for method in ("flow", "t16", "tv16")}
    for case, paths, transfer in sb.panel(panel):
        seed, _, graph, _, _, ids, predict, _ = case
        scores = hi.geometry(graph, panel, transferred=transfer is not None)
        for method, counts in summary.items():
            direct = published[panel, seed, method + "_cut"]
            k = published[panel, seed, method]["k1"]
            assert k == direct["k1"]
            score = scores[method]
            raw = sorted(score, key=lambda e: (-score[e], e))
            rounded = sorted(score, key=lambda e: (-round(score[e], 12), e))
            # Unique integer ranks implement exactly the raw prefilter order,
            # even though rg.cut rounds its own input to 12 decimal places.
            revised = rg.cut(graph, {e: -i for i, e in enumerate(raw)}, k)
            original = rg.cut(graph, score, k)
            before, after = [predict(part, True) for part in (original, revised)]
            assert before.count("C") == direct["overall"]
            assert "".join(before[i] for i in ids) == direct["post"]
            assert sum(original[u] == original[v] == original[z] != original[w]
                       for u, v, z, w in paths) == direct["joint"]
            budget = round(hi.Q * len(score))
            counts.update(
                runs=1,
                changed_partitions=int(revised != original),
                replaced_in_top5=len(set(raw[:budget]) - set(rounded[:budget])),
                changed_target_statuses=sum(before[i] != after[i] for i in ids),
                delta_correct=sum(after[i] == "C" for i in ids) - direct["target"],
                delta_all=after.count("C") - direct["overall"],
                delta_joint=sum(revised[u] == revised[v] == revised[z] != revised[w]
                                for u, v, z, w in paths) - direct["joint"])
    return [dict(panel=panel, method=method, **counts) for method, counts in summary.items()]


if __name__ == "__main__":
    table = {(r["panel"], r["seed"], r["method"]): r for r in hi.load()}
    results = [row for panel in PANELS for row in audit(panel, table)]
    destination = Path(__file__).with_suffix(".csv")
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(destination)

