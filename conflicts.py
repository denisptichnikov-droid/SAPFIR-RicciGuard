"""Exploratory, paired synthetic study of explicit conflicts in functional facts.

Run python conflicts.py. Import resolve() to use the policy alone. Inputs use
the toy_qa convention (relation, subject, object), not RDF tuple order.
"""
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from ricciguard import analyze
from toy_qa import TARGETS, NQ, answer, build, corpus, parse, sentence, summarize, uid

OUT = Path(__file__).resolve().parent / "results" / "conflicts"
SEEDS = list(range(1701, 1733))
BOOT_SEED, B = 62013, 10000
TOL, TAU = 1e-12, 0.25
FUNCTIONAL = frozenset({"made", "site"})
METHODS = ("flow_rank", "overlap_rank", "kappa_rank", "leiden_unique",
           "flow_unique", "flow_gate", "v5_leiden", "v5_flow", "abstain")
STATUS = ("correct", "wrong", "abstain")


def resolve(facts, functional, cost, *, candidate=None, accept=None, atol=TOL):
    """Keep the uniquely cheapest object for each conflicting functional key.

    facts: iterable of (relation, subject, object) with hashable fields.
    functional: explicit set of single-valued relations (one scope/time).
    cost, candidate, accept: callbacks (relation, subject, object) -> float,
    bool, bool. candidate filters before ranking. accept checks the unique
    winner after ranking, with no fallback. No callbacks run for non-conflicts.

    Returns (kept, audit). kept preserves order and duplicate source rows.
    audit maps each conflicting (relation, subject) to a decision. A tie,
    no candidate or rejected winner removes all rows for that key. The input
    remains available, so rejected rows can be reviewed by the caller.
    """
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    if isinstance(functional, (str, bytes)):
        raise TypeError("functional must be a collection of relation names")
    rows = list(facts)
    functional = frozenset(functional)
    groups = defaultdict(dict)
    for r, u, v in rows:
        if r in functional:
            groups[r, u][v] = None
    audit = {}
    for (r, u), objects in groups.items():
        if len(objects) == 1:
            continue
        scores = {v: float(cost(r, u, v)) for v in objects
                  if candidate is None or candidate(r, u, v)}
        if not all(map(math.isfinite, scores.values())):
            raise ValueError("cost must be finite")
        low = min(scores.values(), default=math.inf)
        best = [v for v, c in scores.items() if c - low <= atol]
        decision = {"costs": scores}
        if not best:
            decision["status"] = "no_candidate"
        elif len(best) > 1:
            decision["status"] = "tie"
        elif accept is not None and not accept(r, u, best[0]):
            decision["status"] = "rejected"
        else:
            decision.update(status="selected", winner=best[0])
        audit[r, u] = decision
    kept = [(r, u, v) for r, u, v in rows if (r, u) not in audit
            or ("winner" in audit[r, u] and audit[r, u]["winner"] == v)]
    return kept, audit


def check_resolver():
    rows = [("a", 0, 3), ("a", 0, 2), ("a", 0, 3), ("a", 0, 4)]
    other = [("b", 0, 3), ("b", 0, 1), ("a", 1, 2)]
    def cost(r, u, v):
        assert r == "a" and u == 0
        return abs(v-3)
    for seq in (rows, rows[::-1]):
        kept, audit = resolve(seq+other, {"a"}, cost)
        assert kept == [rows[0], rows[0]] + other and audit["a", 0]["winner"] == 3
    assert not resolve(rows, {"a"}, cost, accept=lambda r,u,v: v != 3)[0]
    assert not resolve(rows, {"a"}, cost, candidate=lambda r,u,v: v != 3)[0]
    assert not resolve(rows, {"a"}, cost, candidate=lambda *x: False)[0]
    assert not resolve(rows, {"a"}, lambda r,u,v: (v-2)*TOL)[0]
    assert resolve(rows, {"a"}, lambda r,u,v: (v-2)*2*TOL)[0] == [rows[1]]


def variants(seed):
    docs, qa, sectors = corpus(seed)
    source = docs["clean"]
    sites = {u: v for r,u,v in map(parse, source) if r == "site"}
    rng = random.Random(100000 + seed)
    intra, flipped = [], []
    for i, (pre, post) in enumerate(zip(source[-TARGETS:], docs["edited"][-TARGETS:])):
        r, u, v = parse(pre)
        _, u2, w = parse(post)
        assert u == u2 and sectors[u] == sectors[v] != sectors[w]
        assert qa[i]["gold"] == uid(sites[v])
        alt = rng.choice(sorted(x for x in sites if x != v and sectors[x] == sectors[v]))
        intra.append(sentence(r, u, alt))
        flipped.append(uid(sites[w]))
    return {"clean": source, "between": docs["edited"],
            "within": source[:-TARGETS] + intra}, qa, flipped


def predict(texts, questions, seed):
    """Only receives the texts and the question strings, never their answer keys."""
    graph, facts = build(texts)
    parts, curv, length, overlap, _ = analyze(graph, seed)
    def edge(u, v):
        return min(u,v), max(u,v)
    def distance(r, u, v):
        return length[edge(u, v)]
    def gate(r, u, v):
        return curv[edge(u, v)] >= TAU - TOL
    def inside(method):
        labels = parts[method]
        return lambda r,u,v: labels[u] == labels[v]
    def constant(*_):
        return 0.
    settings = {
        "flow_rank": (distance, {}),
        "overlap_rank": (lambda r,u,v: -overlap[edge(u,v)], {}),
        "kappa_rank": (lambda r,u,v: -curv[edge(u,v)], {}),
        "leiden_unique": (constant, {"candidate": inside("leiden")}),
        "flow_unique": (constant, {"candidate": inside("flow")}),
        "flow_gate": (distance, {"accept": gate}),
        "abstain": (constant, {}),
    }
    predictions, decisions = {}, {}
    for method in METHODS:
        if method.startswith("v5_"):
            groups = summarize(facts, parts[method[3:]], curv, None)
        else:
            cost, opts = settings[method]
            kept, audit = resolve(facts, FUNCTIONAL, cost, **opts)
            groups = {0: kept}
            decisions[method] = [{"relation": r, "subject": u, **d}
                                 for (r,u), d in audit.items()]
        predictions[method] = [answer(q, groups)["answer"] for q in questions]
    return predictions, decisions


def evaluate(seed):
    docs, qa, flipped = variants(seed)
    questions = [q["question"] for q in qa]
    gold = [q["gold"] for q in qa]
    counter = {"seed": seed, "questions": questions, "original_key": gold,
               "between_alternative_key_targets_only": flipped, "runs": {}}
    rows = []
    for version, texts in docs.items():
        pred, log = predict(texts, questions, seed)
        assert all(len(d) == (0 if version == "clean" else TARGETS) for d in log.values())
        counter["runs"][version] = {"texts": texts, "predictions": pred, "decisions": log}
        tests = [(version, "target", 0, gold[:TARGETS]),
                 (version, "control", TARGETS, gold[TARGETS:]),
                 (version, "all", 0, gold)]
        if version == "between":
            # Use identical predictions, only swapping the key on target questions.
            tests.append(("between_flipped", "target", 0, flipped))
        for method, actual in pred.items():
            if not method.startswith("v5_"):
                assert actual[TARGETS:] == gold[TARGETS:]
                if version == "clean":
                    assert actual == gold
            if version == "between":
                assert all(x in (None, y, z) and y != z
                           for x,y,z in zip(actual, gold, flipped))
            for name, group, offset, expected in tests:
                got = actual[offset:offset+len(expected)]
                assert len(got) == len(expected)
                ok = sum(x == y for x,y in zip(got, expected))
                n = len(got)
                rows.append(dict(seed=seed, version=name, group=group, method=method,
                                 n=n, correct=ok, wrong=n-ok-got.count(None),
                                 abstain=got.count(None)))
    return counter, rows


def aggregate(rows):
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[row["version"], row["group"]][row["method"]].append(row)
    n = len(SEEDS)
    indices = np.random.default_rng(BOOT_SEED).integers(0,n,size=(B,n))
    summary, paired = [], []
    for (version, group), by_method in buckets.items():
        for method, batch in by_method.items():
            assert [r["seed"] for r in batch] == SEEDS
            total = sum(r["n"] for r in batch)
            record = dict(version=version, group=group, method=method, n=total)
            for k in STATUS:
                num = np.array([r[k] for r in batch])
                record[k] = int(num.sum())
                record[k+"_mean_per_corpus"] = float(num.mean())
                record[k+"_pct"] = 100*record[k]/total
                if method == "flow_rank":
                    continue
                diff = np.array([r[k] for r in by_method["flow_rank"]]) - num
                delta = 100*diff/batch[0]["n"]
                lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
                paired.append(dict(version=version, group=group, baseline=method, metric=k,
                                   flow_rank_minus_baseline_pp=float(delta.mean()),
                                   low95_pp=float(lo), high95_pp=float(hi)))
            assert sum(record[k] for k in STATUS) == total
            summary.append(record)
    return summary, paired


def save(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    check_resolver()
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in SEEDS:
        audit, batch = evaluate(seed)
        if seed == SEEDS[0]:
            (OUT/"audit_1701.json").write_text(json.dumps(audit, ensure_ascii=False,
                                                        indent=2), encoding="utf-8")
        rows.extend(batch)
        print(seed, flush=True)
    summary, paired = aggregate(rows)
    save("counts.csv", rows)
    save("summary.csv", summary)
    save("paired.csv", paired)
    for r in summary:
        if r["group"] == "target":
            print(r["version"], r["method"], *(r[k] for k in STATUS))


if __name__ == "__main__":
    main()
