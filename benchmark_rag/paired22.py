"""Paired retrieval analysis, matching questions by dataset and qid.

python paired22.py folder results --target method --controls a b c
Optionally add --expected 2wikimultihopqa=N musique=M to detect omissions
common to all methods. Each dataset contributes half of the macro estimate.

Both percentile intervals resample paired differences within datasets.
Group draws sample whole support-overlap components with replacement and
divide each replicate by its realized number of questions. A single component
cannot estimate between-group uncertainty, so its group bounds are blank.
Macro max_group_share is the worse of the two within-dataset shares.
McNemar concerns independent question pairs only, not clusters. Its Holm
family is all controls x both datasets for complete. Pooling pairs would
test a different estimand from macro, so the latter has no McNemar p-value.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

DATASETS = ("2wikimultihopqa", "musique")
IDENTITY = ("group", "support_key", "hops", "old_support_count",
            "old_support_set", "old_corpus_count", "mentioned")
COLS = ("complete", "recall", "complete5", "recall5", "mrr", "tokens", "used")
REPS, SEED = 5000, 20261222


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def number(x):
    return float({"true": "1", "false": "0"}.get(x.strip().lower(), x))


def integer(x):
    n = number(x)
    require(n.is_integer() and n >= 0, "invalid count")
    return int(n)


def read(folder):
    paths = [folder] if folder.is_file() else sorted(folder.rglob("scores22*.csv"))
    require(paths, "No scores22*.csv in input")
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as src:
            reader = csv.DictReader(src)
            names = reader.fieldnames or []
            require(len(names) == len(set(names)) and
                    set(("dataset","method","qid")+IDENTITY+COLS) <= set(names),
                    f"{path.name} missing or duplicate columns")
            for line, row in enumerate(reader, 2):
                yield f"{path.name} line {line}", row


def validate(records, methods, expected=None):
    require(len(methods) >= 2 and len(methods) == len(set(methods)),
            "Supply one target and distinct controls")
    refs = {d:{} for d in DATASETS}
    seen = set()
    scores = {(d,m):{} for d in DATASETS for m in methods}
    for location, r in records:
        d = r["dataset"].strip()
        if d not in DATASETS:
            continue
        try:
            m, q = r["method"].strip(), r["qid"].strip()
            require(m and q and None not in r, "invalid identifiers or row length")
            require((d,m,q) not in seen, "duplicate prediction")
            seen.add((d,m,q))
            meta = {k:r[k].strip() for k in IDENTITY[:2]}
            meta.update({k:integer(r[k]) for k in IDENTITY[2:]})
            require(meta["group"] and meta["support_key"] and meta["hops"] > 0
                    and meta["old_support_set"] in (0,1), "invalid metadata")
            require(refs[d].setdefault(q,meta) == meta, "unaligned question metadata")
            if m not in methods:
                continue
            x = [number(r[k]) for k in COLS]
            c, a, c5, a5, rr, tokens, used = x
            require(0 <= a <= 1 and 0 <= a5 <= 1 and 0 <= rr <= 1, "metric out of range")
            require(c in (0,1) and c5 in (0,1) and c <= c5 and a <= a5 + 1e-10,
                    "invalid flags or packed scores exceed top five")
            require((c == (a == 1)) and (c5 == (a5 == 1)), "inconsistent recall")
            require(tokens.is_integer() and 0 <= tokens <= 1024 and
                    used.is_integer() and 0 <= used <= 5, "invalid context budget")
            scores[d,m][q] = x
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"{location}: {error}") from error
    result = {}
    for d in DATASETS:
        ids = sorted(refs[d])
        n = len(ids)
        require(n, f"Missing dataset {d}")
        if expected is not None:
            require(n == expected[d], f"{d} expected {expected[d]} questions, found {n}")
        for m in methods:
            require(len(scores[d,m]) == n, f"{d}/{m} needs {n}, found {len(scores[d,m])}")
        meta = {k:np.asarray([refs[d][q][k] for q in ids]) for k in IDENTITY}
        data = np.asarray([[scores[d,m][q] for m in methods] for q in ids], dtype=float)
        result[d] = (meta, data)
    return result


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    answer = np.empty(len(p))
    answer[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return answer


def bootstrap(sums, sizes, seed, reps):
    # sums and sizes are per-unit totals. Each draw is shared by all methods.
    g = len(sizes)
    rng = np.random.default_rng(seed)
    p = np.full(g, 1/g)
    draws = np.empty((reps, sums.shape[1]))
    for start in range(0, reps, 128):
        size = min(reps-start, 128)
        w = rng.multinomial(g, p, size=size).astype(float)
        draws[start:start+size] = (w @ sums) / (w @ sizes)[:,None]
    return draws


def slices(meta):
    yield "old_support_count=0", meta["old_support_count"] == 0
    yield "old_support_set=0", meta["old_support_set"] == 0
    yield "old_corpus_count=0", meta["old_corpus_count"] == 0
    yield "mentioned=0", meta["mentioned"] == 0
    yield "mentioned>0", meta["mentioned"] > 0
    for h in np.unique(meta["hops"]):
        yield f"hops={h}", meta["hops"] == h


def summarize(data, methods, reps=REPS):
    summary, contrasts, diagnostics = [], [], []
    means, qdraws, gdraws, sizes = {}, {}, {}, {}
    for i, d in enumerate(DATASETS):
        meta, x = data[d]
        n = len(x)
        _, group = np.unique(meta["group"], return_inverse=True)
        group = group.reshape(-1)
        counts = np.bincount(group)
        g = len(counts)
        sizes[d] = dict(n=n, groups=g, max_group_share=counts.max()/n,
                        unique_support_sets=len(np.unique(meta["support_key"])))
        means[d] = x.mean(axis=0)
        diff = (x[:, :1, :2]-x[:, 1:, :2]).reshape(n,-1)
        qdraws[d] = bootstrap(diff, np.ones(n), SEED+2*i, reps)
        group_sums = np.zeros((g, diff.shape[1]))
        np.add.at(group_sums, group, diff)
        gdraws[d] = (bootstrap(group_sums, counts.astype(float), SEED+2*i+1, reps)
                     if g > 1 else None)
        for label, mask in slices(meta):
            sub = x[mask]
            avg = sub.mean(axis=0) if len(sub) else np.full(x.shape[1:], np.nan)
            groups = len(np.unique(meta["group"][mask]))
            for j, m in enumerate(methods):
                diagnostics.append(dict(dataset=d, subset=label, method=m,
                                        n=len(sub), groups=groups,
                                        **dict(zip(COLS,avg[j])),
                                        target_minus_method_complete=avg[0,0]-avg[j,0],
                                        target_minus_method_recall=avg[0,1]-avg[j,1]))
    sizes["macro"] = {k:sum(sizes[d][k] for d in DATASETS)
                      for k in ("n","groups","unique_support_sets")}
    sizes["macro"]["max_group_share"] = max(sizes[d]["max_group_share"] for d in DATASETS)
    means["macro"] = np.mean([means[d] for d in DATASETS], axis=0)
    qdraws["macro"] = np.mean([qdraws[d] for d in DATASETS], axis=0)
    gdraws["macro"] = (np.mean([gdraws[d] for d in DATASETS], axis=0)
                       if all(gdraws[d] is not None for d in DATASETS) else None)
    tests = []
    for d in (*DATASETS, "macro"):
        avg = means[d]
        for j,m in enumerate(methods):
            summary.append(dict(dataset=d, method=m, **sizes[d], **dict(zip(COLS,avg[j]))))
        qi = np.quantile(qdraws[d],[.025,.975],axis=0)
        gi = (np.quantile(gdraws[d],[.025,.975],axis=0)
              if gdraws[d] is not None else np.full_like(qi,np.nan))
        for j,m in enumerate(methods[1:],1):
            for a,k in enumerate(COLS[:2]):
                b = 2*(j-1)+a
                row = dict(dataset=d, target=methods[0], control=m, primary=int(j==1),
                           metric=k, **sizes[d], delta=avg[0,a]-avg[j,a],
                           lo=qi[0,b], hi=qi[1,b], group_lo=gi[0,b], group_hi=gi[1,b],
                           wins="", losses="", ties="", p_exact="", p_holm="", reps=reps)
                if d != "macro" and k=="complete":
                    x = data[d][1]
                    pair = x[:,0,0]-x[:,j,0]
                    wins,losses = int((pair>0).sum()),int((pair<0).sum())
                    p = binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.
                    row.update(wins=wins,losses=losses,ties=len(x)-wins-losses,p_exact=p)
                    tests.append(row)
                contrasts.append(row)
    for row,p in zip(tests,holm([t["p_exact"] for t in tests])):
        row["p_holm"]=p
    return summary, contrasts, diagnostics


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            def value(x):
                if isinstance(x,(float,np.floating)):
                    return "" if np.isnan(x) else f"{x:.12g}"
                return x
            writer.writerow({k:value(x) for k,x in row.items()})


def selftest():
    np.testing.assert_allclose(holm([.03,.01,.04,.5]), [.09,.04,.09,.5])
    methods = ["target", "gain", "copy"]
    records = []
    for d,n in zip(DATASETS,(6,4)):
        for i in range(n):
            for m in methods:
                c = int(m!="gain" and i<3)
                row = dict(dataset=d,method=m,qid=f"x{i}",group=i//3,support_key=i//3,
                           hops=2+i%2,old_support_count=i%2,old_support_set=0,
                           old_corpus_count=0,mentioned=1,complete=c,complete5=c,
                           recall=c,recall5=c,mrr=c,tokens=1024,used=5)
                records.append({k:str(v) for k,v in row.items()})
    expected = dict(zip(DATASETS,(6,4)))
    def checked(rows):
        return validate(enumerate(rows),methods,expected)
    a,b,c = summarize(checked(reversed(records)),methods,reps=500)
    assert len(a)==9 and len(b)==12 and a[6]["n"]==10
    assert b[8]["delta"]==.625 and b[8]["p_exact"]==""
    assert b[0]["wins"]==3 and b[0]["p_exact"]==.25 and b[0]["p_holm"]==1
    assert b[4]["max_group_share"]==.75 and b[4]["group_hi"]==1
    assert b[2]["group_lo"]==b[2]["hi"]==0 and b[2]["p_exact"]==1
    assert all(r["n"]==0 for r in c if r["subset"]=="mentioned=0")
    for bad in [records[:-1], records[:-3], records+[records[0]],
                [dict(records[0],group="different")]+records[1:],
                [dict(records[0],tokens="1025")]+records[1:],
                [dict(records[0],used="6")]+records[1:],
                [dict(records[0],recall="nan")]+records[1:]]:
        try:
            checked(bad)
        except ValueError:
            continue
        raise AssertionError("Invalid pair or budget accepted")
    print("Paired checks passed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("results", type=Path, nargs="?")
    p.add_argument("--target")
    p.add_argument("--controls",nargs="+")
    p.add_argument("--expected",nargs=2,metavar="DATASET=N")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        selftest()
        if not a.folder:
            return
    if not (a.folder and a.results and a.target and a.controls):
        p.error("Supply folder results --target METHOD --controls a b ...")
    expected=None
    if a.expected:
        expected = {k:int(v) for k,v in (s.split("=",1) for s in a.expected)}
        require(set(expected)==set(DATASETS),"Expected counts required for both datasets")
    methods = [a.target,*a.controls]
    tables = summarize(validate(read(a.folder),methods,expected),methods)
    a.results.mkdir(parents=True,exist_ok=True)
    for name,rows in zip(("summary","contrasts","diagnostics"),tables):
        write(a.results/(name+".csv"),rows)
    for r in tables[1]:
        if r["primary"] and r["metric"]=="complete":
            print("PAIR",r["dataset"],r["target"],r["control"],r["n"],r["groups"],
                  *[f"{r[k]:.6f}" for k in ("delta","lo","hi","group_lo","group_hi")])


if __name__=="__main__":
    main()
