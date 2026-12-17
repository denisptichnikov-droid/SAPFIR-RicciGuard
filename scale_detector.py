"""Exploratory detector diagnostics on Geo and 2Wiki, after the primary design.

Recheck the operating points from ablation_real/detector.py via cumulative
counts on the ROC curve. A vertical segment includes all zero-cost positives.
"""
from itertools import groupby

import numpy as np

import scale_benchmark as sb
from multi_summary import calc

PANELS = ("geo", "twowiki", "fresh_geo", "fresh_twowiki")


def recall(scores, inserts):
    ranks = sorted(((round(s, 12), int(e in inserts)) for e, s in scores.items()), reverse=True)
    positives = [0]
    negatives = [0]
    for _, group in groupby(ranks, key=lambda x: x[0]):
        flags = [x[1] for x in group]
        hits = sum(flags)
        positives.append(positives[-1] + hits)
        negatives.append(negatives[-1] + len(flags) - hits)
    if positives[-1] != len(inserts) or not positives[-1] or not negatives[-1]:
        raise ValueError("need both edge classes")
    # Keep both ends of a vertical ROC segment. At exactly the segment's
    # abscissa take the higher point, and interpolate within a tied group.
    x = np.asarray(negatives) / negatives[-1]
    y = np.asarray(positives) / positives[-1]
    out = {}
    for rate in (5, 10):
        f = rate / 100
        k = np.searchsorted(x, f, side="right") - 1
        out[f"tpr{rate}"] = y[k] + (f - x[k]) * (y[k+1] - y[k]) / (x[k+1] - x[k])
    return out


def evaluate(name):
    values = {m: [] for m in sb.METHODS if m != "leiden"}
    for case, _, _ in sb.panel(name):
        seed, _, g, ins = case[:4]
        _, methods = sb.scores(g, name)
        for method, rows in values.items():
            rows.append(recall(methods[method], ins))
        print(name, seed, flush=True)
    for method, rows in values.items():
        for key in ("tpr5", "tpr10"):
            result = calc([r[key] for r in values["adaptive"]], [r[key] for r in rows],
                          sb.weights(len(rows)))
            yield dict(panel=name, baseline=method, metric=key,
                       **{k: sb.fmt(result[k]) for k in ("value", "reference_value", "delta", "lo", "hi")})


if __name__ == "__main__":
    sb.OUT.mkdir(exist_ok=True, parents=True)
    sb.write_csv(sb.OUT / "detector.csv", (row for name in PANELS for row in evaluate(name)))
