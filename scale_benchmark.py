"""Paired evaluation of scale_choice. See SCALE_PROTOCOL.md for the frozen rules."""
import argparse
import csv
import json
from pathlib import Path
import random
from functools import lru_cache

import networkx as nx
import numpy as np

import external as ex
import hybrid4_data as hd
import hybrid4_geometry
import multi_run as mr
import multi_metrics
import multi_summary as ms
import ricciguard as rg
from multiscale import TIMES
from scale_choice import choices

OUT = Path(__file__).resolve().parent / "results" / "scale"
FRESH = range(1501, 1517)
PANELS = ("geo", "twowiki", "hubs", "hotpot", "fresh_geo", "fresh_twowiki",
          "fresh_hubs", *hd.DATASETS)
SELECTORS = ("adaptive", "bridge", "spectrum")
METHODS = (*mr.METHODS, "tv16", "tv_auto", *SELECTORS)
FIELDS = ("inside40", "step40", "auc_support", "auc_all", "target", "joint",
          "overall", "clean", "inside_k", "broken_k")
BASE = tuple(m for m in METHODS if m != "adaptive")


def restored_edits(facts, edits, seed):
    ids = sorted(ex.graph(facts))
    perm = ids.copy()
    random.Random(seed).shuffle(perm)
    back = dict(zip(perm, ids, strict=True))
    return {mr.pair(back[u], back[v]) for u, _, v in edits}


def unseen_options(facts, queries):
    # This exclusion belongs to experimental design. The selector never sees it.
    opts = ex.choices(facts, queries)
    used = set()
    for seed in ex.SEEDS:
        edits = ex.instance(facts, queries, opts, seed)[3]
        used.update(restored_edits(facts, edits, seed))
    new = {i: [w for w in ws if mr.pair(queries[i][0], w) not in used]
           for i, ws in opts.items()}
    return {i: ws for i, ws in new.items() if ws}, used


def chain_panel(name, fresh):
    facts, qs = (ex.geo if name == "geo" else ex.wiki)()
    options, old = unseen_options(facts, qs) if fresh else (None, set())
    seeds = FRESH if fresh else ex.SEEDS
    for case in mr.chain_cases(name, seeds=seeds, options=options):
        seed, g, h, inserts, supports, ids, predict, info = case
        edits = info["edits"]
        assert not old.intersection(restored_edits(facts, edits, seed))
        clean, q, check, check_edit = ex.instance(
            facts, qs, options if fresh else ex.choices(facts, qs), seed)
        assert ids == check and edits == check_edit
        paths = []
        for i, (start, _, end) in zip(ids, edits, strict=True):
            u, _, v, _, z = q[i]
            assert u == start
            paths.append((u, v, z, end))
        yield case, paths, None


def transfer_panel(name):
    data = hd.dataset(name)
    canonical = ex.graph(data[0])
    for seed in hd.SEEDS:
        facts, keys, answers, ids, changed = hd.instance(data, seed)
        edits = changed["cycle"]
        g, h = ex.graph(facts), ex.graph(facts + edits)
        inserts = {mr.pair(u, v) for u, _, v in edits}
        assert len(inserts) == len(ids) == len(h.edges) - len(g.edges)
        ix = hd.index(facts)
        unique = [i for i, ans in enumerate(answers) if len(ans) == 1]
        q, paths, supports = [], [], set()
        for i in unique:
            u, r, s = keys[i]
            q.append((u, r, None, s, answers[i][0]))
        for i, (start, rel, end) in zip(ids, edits, strict=True):
            u, r, s = keys[i]
            assert (u, r) == (start, rel)
            ((v, z),) = hd.paths(ix, keys[i])
            paths.append((u, v, z, end))
            supports.update([mr.pair(u, v), mr.pair(v, z)])
        target = [unique.index(i) for i in ids]

        def predict(p, post):
            return ex.statuses(facts + edits if post else facts, q, p)

        assert set(predict(None, False)) == {"C"}
        raw = predict(None, True)
        assert all(raw[i] == "X" for i in target)
        mapping, _, _ = hd.plan(canonical, data[2], seed)
        case = (seed, g, h, inserts, supports, target, predict, {})
        yield case, paths, (canonical, mapping)


def panel(name):
    if name in hd.DATASETS:
        yield from transfer_panel(name)
    elif name == "hotpot":
        for case in mr.docs():
            (u, v), = case[4]
            (a, b), = case[3]
            assert (a in (u, v)) != (b in (u, v))
            yield case, [(u, u, v, b if a in (u, v) else a)], None
    else:
        yield from chain_panel(name.removeprefix("fresh_"), name.startswith("fresh_"))


def tv_scores(g, times):
    """Same lazy walk as multiscale, without shortest-path transport."""
    out = {t: {} for t in times}
    for vertices in nx.connected_components(g):
        if len(vertices) < 2:
            continue
        nodes = sorted(vertices)
        h = g.subgraph(nodes)
        if len(nodes) == 2:
            for scores in out.values():
                scores[tuple(nodes)] = 0.
            continue
        p = nx.to_scipy_sparse_array(h, nodelist=nodes, weight=None, dtype=float, format="csr")
        p = p.multiply(1 / np.asarray(p.sum(axis=1)).reshape(-1, 1)).tocsr()
        m = np.eye(len(nodes))
        edges = sorted(mr.pair(u, v) for u, v in h.edges)
        pos = {v: i for i, v in enumerate(nodes)}
        a, b = np.array([(pos[u], pos[v]) for u, v in edges]).T
        for t in range(1, max(times) + 1):
            m = (m + p @ m) / 2
            if t in out:
                costs = 0.5 * np.abs(m[a] - m[b]).sum(axis=1)
                out[t].update(zip(edges, costs.tolist(), strict=True))
    return out


def scores(g, panel_name, transfer=False):
    selected = choices(g)
    cached_flow = hybrid4_geometry.geometry(g)[1] if transfer else None
    out = mr.score(g, panel_name.endswith("hubs"), flow_lengths=cached_flow)
    tv = tv_scores(g, {16, selected["adaptive"]})
    out.update(tv16=tv[16], tv_auto=tv[selected["adaptive"]])
    for method in SELECTORS:
        out[method] = out["t" + str(selected[method])]
    return selected, out


def remap_scores(clean_scores, mapping, g):
    labels, values = clean_scores
    out = {m: {mr.pair(mapping[u], mapping[v]): w for (u, v), w in ranks.items()}
           for m, ranks in values.items()}
    assert set(out["t1"]) == set(g.edges)
    return labels, out


def correct(s, ids):
    return sum(s[i] == "C" for i in ids)


def measure(case, paths, before, after, baseline=None):
    seed, g, h, ins, sup, ids, predict, _ = case
    p0, p1 = rg.leiden(g, seed), rg.leiden(h, seed)
    k0, k1 = len(set(p0.values())), len(set(p1.values()))
    assert len(paths) == len(ids)
    for m in METHODS:
        if m == "leiden":
            a, b = p0, p1
            auc = dict(support=None, all=None)
            linear = step = None
        else:
            a = rg.cut(g, before[1][m], k0)
            b, auc, curve = multi_metrics.evaluate(h, after[1][m], ins, sup, k1)
            assert len(set(b.values())) == k1
            if auc["support"] is not None:
                row = {"inserts": ins, "supports": sup, "metrics": {m: {"curve": curve}}}
                at = ms.tradeoff(row, m, [0.4])
                linear, step = float(at["linear"][0]), float(at["step"][0])
            else:
                linear = step = None
        pre, post = predict(a, False), predict(b, True)
        assert len(pre) == len(post)
        inside = sum(b[u] == b[v] for u, v in ins)
        broken = sum(b[u] != b[v] for u, v in sup)
        joint = sum(b[u] == b[v] == b[z] != b[w] for u, v, z, w in paths)
        if baseline and m in mr.METHODS:
            saved = baseline["metrics"][m]
            assert (baseline["seed"], baseline["target"], baseline["k0"], baseline["k1"]) == (seed, ids, k0, k1)
            assert (pre, post, inside, broken, auc) == tuple(
                saved[t] for t in ("pre", "post", "passed", "broken", "auc")), (seed, m)
        yield dict(seed=seed, method=m, k0=k0, k1=k1,
                   t0=before[0].get(m, ""), t1=after[0].get(m, ""),
                   edges=after[0]["edges"], bridges=after[0]["bridges"],
                   n=len(post), goals=len(ids), supports=len(sup), inserts=len(ins),
                   inside40=linear, step40=step, auc_support=auc["support"], auc_all=auc["all"],
                   target=correct(post, ids), joint=joint, overall=post.count("C"),
                   clean=pre.count("C"), inside_k=inside, broken_k=broken)


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(name):
    OUT.mkdir(exist_ok=True, parents=True)
    prior = {}
    if name in mr.DATASETS:
        raw = (mr.OUT / (name + ".jsonl")).read_text(encoding="utf-8")
        prior = {r["seed"]: r for r in map(json.loads, raw.splitlines())}
    clean_scores = None
    records = []
    for case, paths, transfer in panel(name):
        seed, g, h = case[:3]
        if transfer:
            canonical, mapping = transfer
            if clean_scores is None:
                clean_scores = scores(canonical, name)
            before = remap_scores(clean_scores, mapping, g)
        else:
            before = scores(g, name)
        after = scores(h, name, transfer is not None)
        records.extend(measure(case, paths, before, after, prior[seed] if prior else None))
        print(name, seed, after[0]["adaptive"], flush=True)
    write_csv(OUT / (name + ".csv"), records)

DEN = dict(target="goals", joint="goals", overall="n", clean="n",
           inside_k="inserts", broken_k="supports")


def load_panel(name):
    with (OUT / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    seeds = (hd.SEEDS if name in hd.DATASETS else FRESH if name.startswith("fresh_")
             else range(8000, 8106) if name == "hotpot" else ex.SEEDS)
    table = {(int(r["seed"]), r["method"]): r for r in rows}
    pairs = {(s, m) for s in seeds for m in METHODS}
    if set(table) != pairs or len(table) != len(rows):
        raise ValueError(f"{name}: missing, extra or duplicated seed/method pair")
    for seed in seeds:
        for method in METHODS:
            r = table[seed, method]
            for key in ("n", "goals", "inserts", "supports", "k0", "k1", "edges", "bridges"):
                assert r[key] == table[seed, "leiden"][key]
            if method in SELECTORS:
                for key in FIELDS:
                    fixed = "t" + r["t0" if key == "clean" else "t1"]
                    assert r[key] == table[seed, fixed][key], (name, seed, method, key)
            assert int(r["joint"]) <= min(int(r["target"]), int(r["inserts"])-int(r["inside_k"]))
            assert 0 <= int(r["target"]) <= int(r["overall"]) <= int(r["n"])
    return {m: [table[s, m] for s in seeds] for m in METHODS}


@lru_cache(maxsize=None)
def weights(size):
    return ms.boot(size)


def paired(rows, baseline, field):
    # Missing values on HotpotQA are restricted to absent direct support edges.
    observed = [(l, r) for l, r in zip(rows, baseline, strict=True)
                if l[field] not in ("", None) and r[field] not in ("", None)]
    if not observed:
        return None
    x, y = zip(*[(float(l[field]), float(r[field])) for l, r in observed])
    den = [int(l[DEN[field]]) for l, _ in observed] if field in DEN else None
    return ms.calc(x, y, weights(len(observed)), den, 1 if field.startswith("auc") else 100)


def fmt(number):
    return f"{round(float(number), 10):.6f}"


def summarize():
    summary, contrasts, selections, ceilings = [], [], [], []
    for name in PANELS:
        table = load_panel(name)
        support_runs = sum(r["auc_support"] != "" for r in table["adaptive"])
        assert support_runs == (65 if name == "hotpot" else len(table["adaptive"]))
        for field in ("inside40", "step40", "target", "joint", "overall"):
            # Optimistic label-aware envelope, separately per run and endpoint.
            sign = -1 if field in ("inside40", "step40") else 1
            by_scale = [table[f"t{t}"] for t in TIMES]
            oracle = [max(rr, key=lambda x: sign * float(x[field] or 0)) for rr in zip(*by_scale)]
            fixed = [paired(rr, rr, field)["value"] for rr in by_scale]
            i = max(range(len(TIMES)), key=lambda j: sign * fixed[j])
            res = paired(table["adaptive"], oracle, field)
            ceilings.append(dict(panel=name, metric=field, time=TIMES[i], best_fixed=fmt(fixed[i]),
                                 adaptive=fmt(res["value"]), oracle=fmt(res["reference_value"])))
        for method in SELECTORS:
            rows = table[method]
            for phase in ("t0", "t1"):
                selections.append(dict(panel=name, method=method, phase=phase, runs=len(rows),
                    **{f"n{t}": sum(r[phase] == str(t) for r in rows) for t in TIMES}))
        for method in METHODS:
            one = dict(panel=name, method=method, runs=len(table[method]), support_runs=support_runs)
            for field in FIELDS:
                res = paired(table["adaptive"], table[method], field)
                one[field] = "" if res is None else fmt(res["reference_value"])
                if res is not None and method in BASE:
                    contrasts.append(dict(panel=name, baseline=method, metric=field,
                        **{k: fmt(res[k]) for k in ("value", "reference_value", "delta", "lo", "hi")}))
            summary.append(one)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "paired.csv", contrasts)
    write_csv(OUT / "oracle.csv", ceilings)
    write_csv(OUT / "choices.csv", selections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="*", help=", ".join(PANELS))
    parser.add_argument("--summarize", action="store_true", help="Use saved rows only")
    args = parser.parse_args()
    if args.summarize and args.panels:
        parser.error("--summarize reads all saved panels")
    if not args.summarize:
        for name in args.panels or PANELS:
            if name not in PANELS:
                parser.error(f"unknown panel {name}")
            run(name)
    if not args.panels:
        summarize()


if __name__ == "__main__":
    main()
