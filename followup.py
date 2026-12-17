"""Fresh perturbations of the same evidence graph. See FOLLOWUP.md."""
from collections import Counter, defaultdict
import csv
import json
import numpy as np
from external import OUT, wiki, choices, graph, instance, rg, lengths, statuses
from hybrid_resolution import candidates, select

RULES = ("degree", "length", "gate", "typed", "typed_gate")


def policy(ix, u, r, s, g, ell, incoming, rule):
    if rule in ("typed", "typed_gate"):
        paths = sorted({(v, z) for v in ix[u, r] for z in ix[v, s]})
        if len(paths) == 2 and len({z for v,z in paths}) == len({v for v,z in paths}) == 2:
            a, b = [len(incoming[r, v]) for v, z in paths]
            if a != b:
                return "chosen", paths[int(a>b)][1]
            if rule == "typed":
                return "T", None
        rule = "gate"
    if rule == "gate":
        action = select(ix, u, r, s, g, ell, (), "degree")
        if action[0] != "T":
            return action
        rule = "length"
    return select(ix, u, r, s, g, ell, (), rule)


def run(facts, queries, seed):
    g = graph(facts)
    labels = rg.leiden(g, seed)
    ix = candidates(facts, labels)
    ell = lengths(g)
    incoming = defaultdict(set)
    for u, r, v in facts:
        incoming[r, v].add(u)
    original = statuses(facts, queries, labels)
    result = {"leiden": original}
    for rule in RULES:
        codes = []
        for u, r, _, s, gold in queries:
            kind, z = policy(ix, u, r, s, g, ell, incoming, rule)
            codes.append(kind if z is None else ("C" if z == gold else "W"))
        result[rule] = "".join(codes)
        assert all(b == "X" or b == a for a, b in zip(codes, original))
    assert all(c == (a if a != "T" else b)
               for a, b, c in zip(result["degree"], result["length"], result["gate"]))
    return result


def view(codes):
    sums = Counter(codes)
    correct, wrong, ties = sums["C"], sums["W"], sums["T"]
    return [len(codes), correct, wrong, len(codes) - correct - wrong, ties, correct + ties/2]


def aggregate(rows):
    n = len(rows)
    draws = np.random.default_rng(11621).multinomial(n, [1/n]*n, size=10000)
    out = {}
    for rule in ("leiden", *RULES):
        x = np.asarray([view(row["answers"][rule]) for row in rows])
        out[rule] = x
    for rule, x in out.items():
        total, c, w, a, t, expected = x.sum(axis=0)
        delta = out["gate"][:, -1] - x[:, -1]
        lo, hi = np.quantile(100 * (draws @ delta) / total, [.025, .975])
        yield dict(rule=rule, n=int(total), correct=int(c), wrong=int(w), abstain=int(a), ties=int(t),
                   expected_correct=expected, correct_pct=100*c/total, expected_pct=100*expected/total,
                   gate_minus_rule_pp=100*delta.sum()/total, lo=lo, hi=hi)


def main():
    f, q = wiki()
    opts = choices(f, q)
    rows = []
    for seed in range(1101,1125):
        clean, qs, targets, extra = instance(f, q, opts, seed)
        codes = run(clean+extra, qs, seed)
        rows.append(dict(seed=seed, target=targets, edits=extra,
                         answers={k:"".join(v[i] for i in targets) for k,v in codes.items()}))
        print("Completed", seed, flush=True)
    (OUT/"followup.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows),
                                      encoding="utf-8", newline="\n")
    summary = list(aggregate(rows))
    with (OUT/"followup.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
