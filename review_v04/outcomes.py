"""Post-hoc diagnostics from frozen v0.4.0 predictions. No graph fitting."""
import csv
import json
from collections import Counter
from pathlib import Path

from multi_run import METHODS
from multi_summary import boot, calc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review_v04"


def load(dataset):
    path = ROOT / "results" / "multiscale" / f"{dataset}.jsonl"
    with path.open(encoding="utf-8") as stream:
        return [json.loads(row) for row in stream]


def counts():
    """Only edited targets; A=no path, X=multiple objects, W=unique wrong."""
    for dataset in ("twowiki", "hubs", "geo"):
        rows = load(dataset)
        if len(rows) != 16 or any(len(r["target"]) != 48 for r in rows):
            raise ValueError(f"{dataset}: expected 16 paired runs of 48 targets")
        for method in METHODS:
            c = Counter(r["metrics"][method]["post"][i]
                        for r in rows for i in r["target"])
            if set(c) - set("CAXW"):
                raise ValueError(f"Unknown code in {dataset}, {method}")
            yield dict(dataset=dataset, method=method, n=sum(c.values()),
                       correct=c["C"], no_path=c["A"], multiple=c["X"], wrong=c["W"])


def joint_hotpot():
    """Both supports must stay together and the inserted edge must be separated."""
    rows = load("hotpot")
    if len(rows) != 106 or any(len(r["inserts"]) != 1 for r in rows):
        raise ValueError("Expected 106 questions with one insertion each")
    w = boot(len(rows))
    by_method = {}
    for method in METHODS:
        records = [r["metrics"][method] for r in rows]
        by_method[method] = [int(a["post"] == "C" and a["passed"] == 0) for a in records]
    for method, hits in by_method.items():
        together = sum(r["metrics"][method]["post"] == "C" for r in rows)
        inside = sum(r["metrics"][method]["passed"] for r in rows)
        s = calc(hits, by_method["leiden"], w)
        yield dict(method=method, n=len(rows), supports_together=together,
                   insertions_inside=inside, joint_hits=sum(hits),
                   joint_pct=round(s["value"], 4), delta_vs_leiden_pp=round(s["delta"], 4),
                   lo_pp=round(s["lo"], 4), hi_pp=round(s["hi"], 4))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for name, rows in (("fixed_k_outcomes", list(counts())),
                       ("hotpot_joint", list(joint_hotpot()))):
        with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows), "rows")


if __name__ == "__main__":
    main()
