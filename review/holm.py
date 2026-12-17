"""Holm sensitivity over six panels per access policy and jointly over both."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path
import numpy as np
from access import table, PANELS

HERE = Path(__file__).parent


def adjusted(ps):
    out = {}
    value = 0.
    for i, key in enumerate(sorted(ps, key=ps.get)):
        value = max(value, (len(ps)-i) * ps[key])
        out[key] = min(1., value)
    return out


def evaluate():
    with (HERE/"access_runs.csv").open(encoding="utf-8") as src:
        data = list(csv.DictReader(src))
    diffs = defaultdict(dict)
    for r in data:
        if r["access"] in ("leiden", "all"):
            diffs[r["access"], r["panel"]].setdefault(r["seed"], {})[r["rule"]] = int(r["u1"])
    raw = {}
    for key, visits in diffs.items():
        d = np.array([a["flow"]-a["plain"] for a in visits.values()])
        flips = np.array(list(product((-1, 1), repeat=len(d))))
        raw[key] = float(np.mean(abs(flips @ d) >= abs(d.sum())))
    if len(raw) != 2 * len(PANELS):
        raise ValueError("unexpected test family")
    both = adjusted(raw)
    for access in ("all", "leiden"):
        family = adjusted({k:v for k,v in raw.items() if k[0] == access})
        for panel in PANELS:
            key = access, panel
            yield dict(panel=panel, access=access, p=raw[key],
                       holm6=family[key], holm12=both[key])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    table(list(evaluate()), "holm.csv", parser.parse_args().check)
