"""Summarize paired interventions by source index, never by individual edge."""
from collections import defaultdict
import csv
import gzip
import json
from statistics import mean

import numpy as np

from green_benchmark import CASES, METHODS, OUT, ROOT, SOURCES, save

METRICS = ("auc", "recall5", "top1", "bridge_auc", "bridge_recall5", "matched_auc",
           "broken", "path", "cut", "joint")
B = 10000


def group_rows(rows):
    by_key = defaultdict(dict)
    for row in rows:
        key = row["case"], row["source"], int(row["seed"])
        if row["method"] in by_key[key]:
            raise ValueError(f"duplicate result {key}")
        by_key[key][row["method"]] = row
    if not by_key:
        raise ValueError("empty results")
    panels = defaultdict(lambda: defaultdict(list))
    for (case, name, seed), trial in sorted(by_key.items()):
        if set(trial) != {"leiden", *METHODS}:
            raise ValueError("incomplete trial")
        for key in ("k", "targets", "target_bridges", "n", "m", "bridges"):
            if len({r[key] for r in trial.values()}) != 1:
                raise ValueError(f"unmatched {key}")
        for r in trial.values():
            if float(r["joint"]) > min(float(r["cut"]), float(r["path"])):
                raise ValueError("invalid joint count")
        panels[case][name].append(trial)
    return panels


def average(rows, method, metric):
    vals = [float(t[method][metric]) for t in rows if t[method][metric] != ""]
    return mean(vals) if vals else None


def aggregate(panel, panels):
    main, pairs, details = [], [], []
    clusters = {}
    if panel == "musique":
        manifest = json.loads((ROOT / "data/musique/manifest.json").read_text())
        clusters = {r["id"]: r["source_component"] for r in manifest["graphs"]}
    for case, sources in sorted(panels.items()):
        total = sum(len(x) for x in sources.values())
        changes = sum(int(t["leiden"]["targets"]) for x in sources.values() for t in x)
        bridges = sum(int(t["leiden"]["target_bridges"]) for x in sources.values() for t in x)
        stats = {}
        for m in ("leiden", *METHODS):
            by_graph = {s: {k: average(x, m, k) for k in METRICS} for s, x in sources.items()}
            stats[m] = by_graph
            def fmt(values):
                values = [v for v in values if v is not None]
                return f"{mean(values):.7f}" if values else ""
            for s, record in by_graph.items():
                details.append(dict(panel=panel, case=case, source=s, method=m,
                                    trials=len(sources[s]), **{k: fmt([v]) for k, v in record.items()}))
            main.append(dict(panel=panel, case=case, method=m, graphs=len(sources),
                             trials=total, targets=changes, target_bridges=bridges,
                             **{k: fmt(v[k] for v in by_graph.values()) for k in METRICS}))
        # Trials on the same book or on overlapping pairs are not independent corpora.
        if case in ("legacy", "union", "unchanged"):
            continue
        rng = np.random.default_rng(81471)
        # A graph may share text units with other MuSiQue graphs. Resample
        # connected components of the overlap graph, retaining the graph mean.
        _, group = np.unique([clusters.get(s, s) for s in sources], return_inverse=True)
        size = len(set(group))
        weights = rng.multinomial(size, [1/size]*size, size=B)[:, group].astype(float)
        weights /= weights.sum(axis=1, keepdims=True)
        for ref in ("re", "ricci", "rg", "eg", "green", "re_forest", "rg_residual",
                    "betweenness", "leiden"):
            for metric in ("recall5", "joint", "broken"):
                if ref == "leiden" and metric == "recall5":
                    continue
                diff = np.array([stats["reg"][s][metric] - stats[ref][s][metric]
                                 for s in sources]) * 100
                lo, hi = np.quantile(weights @ diff, [.025, .975])
                pairs.append(dict(panel=panel, case=case, reference=ref, metric=metric,
                                  graphs=len(sources), clusters=size, delta_pp=f"{diff.mean():.5f}",
                                  lo=f"{lo:.5f}", hi=f"{hi:.5f}",
                                  wins=int((diff > 1e-6).sum()), losses=int((diff < -1e-6).sum())))
    return main, pairs, details


def read_runs(name, refresh=False):
    path = OUT / (name + ".csv")
    archive = OUT / (name + ".csv.gz")
    if refresh:
        archive.write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))
    with gzip.open(archive, "rt", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize(refresh=False):
    main, comparisons, details = [], [], []
    for panel, stem in [("indexes", "runs"), ("musique", "musique_runs")]:
        panels = group_rows(read_runs(stem, refresh))
        count = sum(len(x) for source in panels.values() for x in source.values())
        if count != {"indexes": 1204, "musique": 1920}[panel]:
            raise ValueError(f"unexpected {panel} trial count {count}")
        if set(panels) != (set(CASES) | ({"legacy", "union"} if panel == "indexes" else set())):
            raise ValueError("missing scenario")
        if panel == "indexes" and set(panels["leaf"]) != set(SOURCES):
            raise ValueError("missing index")
        a, b, d = aggregate(panel, panels)
        main.extend(a)
        comparisons.extend(b)
        if panel == "indexes":
            details.extend(r for r in d if r["case"] != "union")
    return main, comparisons, details


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="recompress freshly recomputed trial CSVs")
    args = parser.parse_args()
    for name, table in zip(("summary.csv", "paired.csv", "indexes.csv"), summarize(args.refresh)):
        save(name, table)
