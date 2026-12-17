"""Paired retrieval experiment. Fix the available typed paths before applying a score."""
import argparse
import csv
import io
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import query_benchmark as qb
import hybrid_index as hi
import multi_summary as ms

PANELS = ("fresh_geo", "fresh_twowiki", "heldwiki", "kinship", "media", "nobel")
COUNTS = ("target", "wrong", "abstain", "u1", "u2", "overall", "conflicts", "missing")


def saved(folder):
    with (ROOT / "results" / folder / "runs.csv").open(encoding="utf-8") as src:
        return {(r["panel"], int(r["seed"]), r["method"]): r for r in csv.DictReader(src)}


def pairs(observed, keys, part, lengths):
    ix = qb.hd.index(observed)
    for u, r, s in keys:
        available = [(v, z) for v, z in qb.hd.paths(ix, (u, r, s))
                     if part is None or part[u] == part[v] == part[z]]
        raw = {z for v, z in available}
        chosen = qb.decide("flow", lengths, u, r, available)[0]
        if len(raw) < 2 and raw != chosen:
            raise ValueError("the threshold changed an unambiguous or empty answer set")
        yield raw, chosen


def evaluate(panel, seed, facts, queries, ids, edits, prev, indexed):
    observed = facts + edits
    h = qb.ex.graph(observed)
    lengths = (qb.hybrid4_geometry.geometry(h)[1] if panel in qb.hd.DATASETS
               else qb.ex.lengths(h))
    levels = {e: round(float(x), 12) for e, x in lengths.items()}
    parts = {"all": None, "leiden": qb.rg.leiden(h, seed),
             "prefilter": hi.prefilter(h, lengths, seed)[0]}
    keys = [(u, r, s) for u, r, v, s, z in queries]
    for access, part in parts.items():
        answers = list(pairs(observed, keys, part, levels))
        for mode, col in (("plain", 0), ("flow", 1)):
            flags = [("C" if winners == {query[-1]} else "W" if len(winners) == 1 else "A")
                     for query, options in zip(queries, answers, strict=True)
                     for winners in (options[col],)]
            c = sum(flags[i] == "C" for i in ids)
            w = sum(flags[i] == "W" for i in ids)
            row = dict(panel=panel, seed=seed, access=access, rule=mode, goals=len(ids),
                       n=len(queries), target=c, wrong=w, abstain=len(ids)-c-w,
                       u1=c-w, u2=c-2*w, overall=flags.count("C"),
                       conflicts=sum(len(answers[i][0]) > 1 for i in ids),
                       missing=sum(len(answers[i][0]) == 0 for i in ids))
            ref = None
            if access == "all":
                ref = prev[panel, seed, "full" if not col else "flow"]
            elif not col:
                ref = indexed[panel, seed, "leiden" if access == "leiden" else "flow"]
            if ref:
                for k in ("goals", "n", "target", "wrong", "abstain", "overall", "u1"):
                    if row[k] != int(ref[k]):
                        raise ValueError((panel, seed, access, k, row[k], ref[k]))
            yield row


def compare(rows):
    for panel in PANELS:
        for access in ("all", "leiden", "prefilter"):
            group = [r for r in rows if r["panel"] == panel and r["access"] == access]
            a, b = ([r for r in group if r["rule"] == mode] for mode in ("flow", "plain"))
            for sample in (a, b):
                if [r["seed"] for r in sample] != list(qb.PANELS[panel]):
                    raise ValueError("incomplete or misaligned panel")
            w = ms.boot(len(a))
            result = dict(panel=panel, access=access, runs=len(a),
                          goals=sum(r["goals"] for r in a), n=sum(r["n"] for r in a))
            for metric in COUNTS:
                den = [r["n" if metric == "overall" else "goals"] for r in a]
                x, y = ([r[metric] for r in sample] for sample in (a, b))
                result["plain_"+metric] = sum(y)
                result["flow_"+metric] = sum(x)
                stats = ms.calc(x, y, w, den)
                if metric in ("target", "u1", "u2", "overall"):
                    for k in ("delta", "lo", "hi"):
                        result[metric+"_"+k] = f"{stats[k]:.6f}"
            yield result


def table(rows, name, check):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / name
    if check:
        if path.read_text(encoding="utf-8") != f.getvalue():
            raise ValueError(f"{name} changed")
    else:
        path.write_text(f.getvalue(), encoding="utf-8", newline="")
    print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    previous, indexed = saved("surgery"), saved("hybrid_index")
    data = []
    for panel in PANELS:
        for case in qb.cases(panel):
            data.extend(evaluate(panel, *case, previous, indexed))
        print(panel, flush=True)
    table(data, "access_runs.csv", args.check)
    table(list(compare(data)), "access.csv", args.check)
