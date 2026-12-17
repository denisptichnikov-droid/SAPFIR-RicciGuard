"""Evaluate the frozen v0.4.0 selector protocol on projected two-hop facts.

Run 'python hybrid4.py' for all datasets or list dataset names. Use
'python hybrid4.py --summarize' to rebuild summaries from all saved runs.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import fsum
import numpy as np

from external import graph, rg
from followup import policy
from hybrid4_data import DATASETS, SEEDS, OUT, dataset, index, instance, paths
from hybrid4_geometry import geometry

CONTROLS = ("leaves", "inverse", "common", "initial")
PRIMARY = ("leiden", "typed_degree", "typed_gate")
RULES = PRIMARY + CONTROLS + ("degree", "gate")
EPS = 1e-12
PREFIX = "selector_"


def choose(pair, scores):
    """Larger score is preferred. None means that neither candidate wins."""
    a, b = scores
    return None if abs(a - b) <= EPS else pair[int(b > a)][1]


def visible_set(ends, pick, *, enumerate_all=False):
    """A request for a list bypasses single-answer selection regardless of the key."""
    return set(ends) if enumerate_all or pick is None else {pick}


def resolve(key, ix, incoming, g, k0, ell):
    """No labels, target membership or insertion log are available here."""
    u, r, s = key
    pair = paths(ix, key)
    ends = sorted({z for _, z in pair})
    if len(ends) != 2 or len(pair) != 2 or pair[0][0] == pair[1][0]:
        return ends, dict.fromkeys(RULES, ends[0] if len(ends) == 1 else None)

    vs = [v for v, _ in pair]
    edges = [tuple(sorted((u, v))) for v in vs]
    degrees = choose(pair, [-g.degree[v] for v in vs])
    typed = choose(pair, [-len(incoming[r, v]) for v in vs])
    base = typed if typed is not None else degrees
    shorter = choose(pair, [-ell[e] for e in edges])
    chosen = dict(leiden=None, typed_degree=base, degree=degrees,
                  gate=degrees if degrees is not None else shorter)
    if base is not None:
        chosen.update(dict.fromkeys(("typed_gate", *CONTROLS), base))
    else:
        neighbors = [[w for w in g[v] if w != u] for v in vs]
        chosen["typed_gate"] = shorter
        chosen["leaves"] = choose(pair, [-sum(g.degree[w] == 1 for w in nn) for nn in neighbors])
        chosen["inverse"] = choose(pair, [-fsum(1/g.degree[w] for w in nn) for nn in neighbors])
        chosen["common"] = choose(pair, [sum(w in g[u] for w in nn) for nn in neighbors])
        chosen["initial"] = choose(pair, [k0[e] for e in edges])
    return ends, chosen


def evaluate(facts, keys, answers, seed, clean):
    g = graph(facts)
    labels = rg.leiden(g, seed)
    k0, ell = geometry(g)
    ix = index(facts, labels)
    incoming = defaultdict(set)
    for u, r, v in facts:
        incoming[r, v].add(u)
    codes = {m: [] for m in RULES}
    lists = []
    for i, (q, gold) in enumerate(zip(keys, answers, strict=True)):
        ends, picks = resolve(q, ix, incoming, g, k0, ell)
        # Compare actual answer IDs with the v0.3 selector including skipped queries.
        for rule in ("typed_gate", "gate"):
            _, value = policy(ix, *q, g, ell, incoming, rule)
            assert picks[rule] == value
        two = len(ends) == 2 and len(paths(ix, q)) == 2 and len({v for v,_ in paths(ix, q)}) == 2
        if clean:
            assert set(ends).issubset(gold)
            if len(gold) == 1:
                assert len(set(picks.values())) == 1
            else:
                # The set-valued endpoint returns all available objects unless
                # a strict winner is actively chosen. No gold-based routing.
                lists.append(dict(id=i, available=ends, gold=gold,
                                  typed_degree=picks["typed_degree"], typed_gate=picks["typed_gate"]))
        for m in RULES:
            z = picks[m]
            if z is None:
                status = "A" if not ends else "T" if two and m!="leiden" else "X"
            else:
                assert z in ends
                status = "C" if z in gold else "W"
            codes[m].append(status)
    return dict(blocks=len(set(labels.values())), cases={m:"".join(code) for m,code in codes.items()},
                multi=lists)


def evaluate_seed(data, seed):
    clean, keys, answers, focus, changed = instance(data, seed)
    unique = [i for i, a in enumerate(answers) if len(a)==1]
    result = dict(seed=seed, focus=focus, edits=changed, unique=unique, runs={})
    assert set(focus).issubset(unique)
    for mode, add in {"clean": [], **changed}.items():
        run = evaluate(clean+add, keys, answers, seed, mode=="clean")
        codes = run["cases"]
        if mode=="clean":
            assert all(len({codes[m][i] for m in RULES})==1 for i in unique)
        else:
            assert all(codes["leiden"][i]!="X" or codes["typed_degree"][i] in "CWT" for i in focus)
            for i in focus:
                if codes["typed_degree"][i]=="T":
                    assert all(codes[m][i] in "CWT" for m in (*CONTROLS,"typed_gate"))
                else:
                    assert all(codes[m][i]==codes["typed_degree"][i] for m in (*CONTROLS,"typed_gate"))
        result["runs"][mode] = run
    return result


def masks(row, mode):
    unique = set(row["unique"])
    focus = set(row["focus"])
    if mode=="clean":
        return {"unique": sorted(unique), "future_targets": sorted(focus)}
    return {"target": sorted(focus), "nontarget": sorted(unique-focus)}


def boot(n):
    return np.random.default_rng(41312).multinomial(n, [1/n]*n, size=10000)


def pct(n, d):
    return float(100*n/d) if d else None


def paired(a, b, d, weights):
    """Point difference and percentile CI in points, by whole perturbation replicate."""
    a, b, d = (np.array(x, dtype=float) for x in (a,b,d))
    if not d.sum():
        return dict(delta=None, lo=None, hi=None, draws_used=0)
    den = weights @ d
    valid = den>0
    draws = 100*(weights @ (a-b))[valid]/den[valid]
    lo, hi = np.quantile(draws,[.025,.975])
    return dict(delta=pct((a-b).sum(), d.sum()), lo=float(lo), hi=float(hi), draws_used=len(draws))


def subset(rows, mode, segment):
    answer = []
    for row in rows:
        ids = masks(row, mode)[segment]
        code = row["runs"][mode]["cases"]
        answer.append({m:"".join(code[m][i] for i in ids) for m in RULES})
    return answer


def counts_for(rows, name):
    for mode in ("clean","cycle","random"):
        for seg in masks(rows[0], mode):
            runs = subset(rows, mode, seg)
            for rule in RULES:
                codes = "".join(r[rule] for r in runs)
                n = len(codes)
                counts = Counter(codes)
                c,w,t = counts["C"], counts["W"], counts["T"]
                yield dict(dataset=name, mode=mode, segment=seg, rule=rule, n=n,
                           correct=c, wrong=w, abstain=n-c-w, ties=t, empty=counts["A"],
                           unresolved=counts["X"], coverage=pct(c+w,n), correct_pct=pct(c,n),
                           conditional_pct=pct(c,c+w), expected_pct=pct(c+.5*t,n))


def effects_for(rows, name):
    weights = boot(len(rows))
    for mode in ("cycle", "random"):
        runs = subset(rows, mode, "target")
        n = [len(r["leiden"]) for r in runs]
        pool = {i for row in rows for i in row["focus"]}
        for base, full in (("typed_degree","typed_gate"), ("degree","gate")):
            tied = [r[base].count("T") for r in runs]
            new = ["".join(b for a,b in zip(r[base], r[full]) if a=="T") for r in runs]
            c = [s.count("C") for s in new]
            w = [s.count("W") for s in new]
            k = sum(c)+sum(w)
            assert k<=sum(tied)
            used = set()
            for row in rows:
                trace = row["runs"][mode]["cases"]
                used.update(i for i in row["focus"] if trace[base][i]=="T" and trace[full][i] in "CW")
            yield dict(dataset=name, mode=mode, rule=full, n=sum(n), distinct_targets=len(pool),
                       conflicts=sum(r["leiden"].count("X") for r in runs), tied=sum(tied),
                       decisions=k, distinct_decided=len(used), correct=sum(c), wrong=sum(w),
                       decided_pct=pct(k,sum(n)), conditional_pct=pct(sum(c),k),
                       **paired(c,[(a+b)/2 for a,b in zip(c,w)],n,weights))


def controls_for(rows, name):
    weights = boot(len(rows))
    for mode in ("cycle","random"):
        runs = subset(rows,mode,"target")
        for rule in ("random",*CONTROLS,"leaves_shared"):
            pairs = []
            for run in runs:
                control = run["leaves" if rule=="leaves_shared" else rule] if rule!="random" else run["typed_degree"]
                pairs.append([(a,b) for base,a,b in zip(run["typed_degree"],run["typed_gate"],control)
                              if base=="T" and (rule!="leaves_shared" or (a in "CW" and b in "CW"))])
            n = [len(p) for p in pairs]
            score = {"C":1.0, "W":0.0, "T":.5}
            flow = [sum(score[a] for a,b in p) for p in pairs]
            other = [sum(score[b] for a,b in p) for p in pairs]
            yield dict(dataset=name,mode=mode,control=rule,n=sum(n),
                       flow_pct=pct(sum(flow),sum(n)),control_pct=pct(sum(other),sum(n)),
                       flow_decided=sum(a!="T" for p in pairs for a,b in p),
                       control_decided=sum(b!="T" for p in pairs for a,b in p),
                       **paired(flow,other,n,weights))


def lists_for(rows, name):
    # Micro recall counts each true terminal object once per query and seed.
    cases = [v for row in rows for v in row["runs"]["clean"]["multi"]]
    total = sum(len(v["gold"]) for v in cases)
    for rule in PRIMARY:
        cut = exact = found = 0
        for v in cases:
            gold, observed = set(v["gold"]), set(v["available"])
            pick = v.get(rule)
            output = visible_set(observed, pick, enumerate_all=rule=="leiden")
            assert output.issubset(observed) and observed.issubset(gold)
            cut += int(output!=observed)
            exact += int(output==gold)
            found += len(output & gold)
        yield dict(dataset=name, rule=rule, n=len(cases), distinct=len({v["id"] for v in cases}),
                   narrowed=cut, exact=exact, exact_pct=pct(exact,len(cases)),
                   retained=found, gold=total, recall_pct=pct(found,total))


def raw(name):
    return OUT / f"{PREFIX}{name}.jsonl"


def save_csv(title, rows):
    with (OUT/f"{PREFIX}{title}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(names):
    loaded = {}
    for name in names:
        rows = [json.loads(s) for s in raw(name).read_text(encoding="utf-8").splitlines()]
        assert [r["seed"] for r in rows]==list(SEEDS)
        loaded[name] = rows
    for title, fn in (("counts",counts_for),("effects",effects_for),
                      ("controls",controls_for),("lists",lists_for)):
        result = [record for name,rows in loaded.items() for record in fn(rows,name)]
        save_csv(title, result)
        if title=="effects":
            for rec in result:
                if rec["rule"]=="typed_gate":
                    print(rec, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="heldwiki, kinship, media, nobel (default all)")
    parser.add_argument("--summarize", action="store_true",help="Recompute aggregate tables only")
    args = parser.parse_args()
    names = args.datasets or list(DATASETS)
    if not set(names).issubset(DATASETS):
        parser.error(f"Choose among {DATASETS}")
    OUT.mkdir(exist_ok=True,parents=True)
    if not args.summarize:
        for name in names:
            data = dataset(name)
            lines = []
            for seed in SEEDS:
                row = evaluate_seed(data,seed)
                lines.append(json.dumps(row,separators=(",",":"),sort_keys=True))
            raw(name).write_text("\n".join(lines)+"\n", encoding="utf-8",newline="\n")
            print("Saved",name, flush=True)
    # A partial run includes any other completed datasets in the summaries.
    summarize([d for d in DATASETS if raw(d).exists() and (not args.summarize or d in names)])


if __name__=="__main__":
    main()
