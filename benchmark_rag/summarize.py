"""Paired QA comparisons. Run: python summarize.py scores results [--partial]."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

DATASETS = ("hotpotqa", "2wikimultihopqa", "musique")
MAIN = ("rag", "knn", "hybrid", "hippo", "linear")
METHODS = MAIN + ("protect", "hybridW", "global", "denseknn")
RETR = ("complete", "recall", "mrr", "complete5", "recall5", "ndcg5")
QA = ("em", "f1")
PACK = ("context_tokens", "used", "truncated")
GEN = ("prompt_tokens", "completion_tokens")
COLS = RETR + PACK + QA + GEN
REPS = 5000
SEED = 20261219


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return float({"True": "1", "False": "0"}.get(x, x))


def parse(row, partial):
    d, m, q = row["dataset"], row["method"], row["qid"].strip()
    idx, n, hops = (int(row[k]) for k in ("idx", "n", "hops"))
    require(d in DATASETS and m in METHODS and q and 0 <= idx < n and hops > 0, "row identity")
    v = {k: number(row[k]) for k in RETR + PACK}
    require(all(0 <= v[k] <= 1 for k in RETR), "retrieval range")
    require(v["complete"] in (0,1) and v["complete5"] in (0,1), "complete flags")
    require(v["complete"] <= v["complete5"] and v["recall"] <= v["recall5"] + 1e-10,
            "packed scores exceed full retrieval")
    require(all(v[k].is_integer() for k in PACK) and 0 <= v["context_tokens"] <= 1024
            and 0 <= v["used"] <= 5 and v["truncated"] in (0,1), "context budget")
    require(not v["truncated"] or v["used"] == 1, "truncation after first document")
    available = [bool((row.get(k) or "").strip()) for k in QA]
    require(available[0] == available[1], "incomplete answer record")
    if available[0]:
        require(m in MAIN, "unexpected generation for ablation")
        for k in QA + GEN:
            v[k] = number(row[k])
        require(v["em"] in (0,1) and 0 <= v["f1"] <= 1, "answer range")
        require(all(v[k].is_integer() for k in GEN) and v["context_tokens"] <= v["prompt_tokens"]
                and 0 < v["prompt_tokens"] <= 4096 and 0 <= v["completion_tokens"] <= 32
                and v["prompt_tokens"] + v["completion_tokens"] <= 4096, "generation budget")
    else:
        require(partial or m not in MAIN, "missing answer")
    # Never mix available and missing answer samples in retrieval-only mode.
    if partial or m not in MAIN:
        v.update({k: np.nan for k in QA + GEN})
    return d, m, idx, (q, n, hops), [v[k] for k in COLS]


def read_scores(folder):
    for path in sorted(folder.rglob("scores*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as src:
            for line, row in enumerate(csv.DictReader(src), 2):
                yield f"{path}:{line}", row


def validate(records, partial=False):
    data = {}
    refs = {d: {} for d in DATASETS}
    for location, row in records:
        try:
            d, m, i, identity, record = parse(row, partial)
            require(refs[d].setdefault(i, identity) == identity, "unaligned question / hop count")
            bucket = data.setdefault((d,m), {})
            require(i not in bucket, "duplicate prediction")
            bucket[i] = record
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"{location}: {exc}") from exc
    result = {}
    for d in DATASETS:
        require(0 in refs[d], f"{d}: missing index 0")
        n = refs[d][0][1]
        require(len(refs[d]) == n and len({q for q,_,_ in refs[d].values()}) == n
                and all(k == n for _,k,_ in refs[d].values()), f"{d}: duplicate IDs or inconsistent counts")
        for m in METHODS:
            rows = data.get((d,m), {})
            require(len(rows) == n, f"{d}/{m}: expected {n}, found {len(rows)}")
            result[d,m] = np.asarray([rows[i] for i in range(n)], dtype=float)
    return result


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def summarize(data, partial=False, reps=REPS):
    # Each dataset draws its own question-level bootstrap sample. The same
    # counts apply to all methods/metrics. Macro is the unweighted mean of
    # the three dataset means, including in each bootstrap replicate.
    rng = np.random.default_rng(SEED)
    pairs = [(m,k) for m in METHODS if m != "hybrid"
             for k in (("complete","recall") + (QA if m in MAIN and not partial else ()))]
    sizes, summary, deltas, tests = {}, [], [], []
    means = {m:[] for m in METHODS}
    estimates, draws = [], []
    for d in DATASETS:
        ref = data[d,"hybrid"]
        n = sizes[d] = len(ref)
        for m in METHODS:
            x = data[d,m]
            avg = x.mean(axis=0)
            means[m].append(avg)
            summary.append(dict(dataset=d, method=m, n=n, **dict(zip(COLS,avg))))
            if m in MAIN and m != "hybrid":
                h = ref[:,0] - x[:,0]
                wins, losses = int(sum(h == 1)), int(sum(h == -1))
                p = binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.
                tests.append(dict(dataset=d, control=m, n=n, wins=wins, losses=losses,
                                  ties=n-wins-losses, p_exact=p))
        diff = np.column_stack([ref[:,COLS.index(k)]-data[d,m][:,COLS.index(k)] for m,k in pairs])
        estimates.append(diff.mean(axis=0))
        boot = np.empty((reps,len(pairs)))
        for lo in range(0,reps,250):
            count=min(reps-lo,250)
            weights = rng.multinomial(n, np.full(n,1/n), size=count)
            boot[lo:lo+count] = (weights @ diff)/n
        draws.append(boot)
    sizes["macro"] = sum(sizes.values())
    for m in METHODS:
        avg = np.mean(means[m],axis=0)
        summary.append(dict(dataset="macro",method=m,n=sizes["macro"],**dict(zip(COLS,avg))))
    estimates.append(np.mean(estimates,axis=0))
    draws.append(np.mean(draws,axis=0))
    for d, point, sim in zip((*DATASETS,"macro"), estimates, draws):
        bounds = np.quantile(sim,[.025,.975],axis=0)
        for i,(m,k) in enumerate(pairs):
            deltas.append(dict(dataset=d,control=m,metric=k,n=sizes[d],delta=point[i],
                               lo=bounds[0,i],hi=bounds[1,i]))
    for row,p in zip(tests,holm([t["p_exact"] for t in tests])):
        row["p_holm12"]=p
    return summary, deltas, tests


def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as dst:
        w = csv.DictWriter(dst, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for row in rows:
            def value(x):
                if isinstance(x,(float,np.floating)):
                    return "" if math.isnan(x) else f"{x:.10g}"
                return x
            w.writerow({k:value(v) for k,v in row.items()})


def selftest():
    np.testing.assert_allclose(holm([.03,.01,.04,.5]),[.09,.04,.09,.5])
    rows = []
    for size,d in enumerate(DATASETS,1):
        for i in range(size):
            for m in METHODS:
                hit = int(m=="hybrid" and d=="hotpotqa")
                r=dict(dataset=d,method=m,idx=i,n=size,qid=f"x{i}",hops=2,
                       **{k:hit for k in RETR},used=5,truncated=0,context_tokens=1024)
                if m in MAIN:
                    r.update(em=hit,f1=hit,prompt_tokens=1150,completion_tokens=32)
                rows.append(r)
    def as_csv(records):
        return enumerate({k:str(v) for k,v in row.items()} for row in records)
    s,b,t = summarize(validate(as_csv(rows)),reps=50)
    assert len(s)==36 and len(b)==96 and len(t)==12
    assert next(r["complete"] for r in s if r["dataset"]=="macro" and r["method"]=="hybrid")==1/3
    assert math.isclose(next(r["lo"] for r in b if r["dataset"]=="macro"),1/3)
    assert t[0]["wins"]==1 and t[0]["p_exact"]==1
    for malformed in (rows[:-1],rows+[rows[0]], [dict(rows[0],qid="wrong")]+rows[1:],
                      [dict(rows[0],context_tokens=1025)]+rows[1:],
                      [dict(rows[0],completion_tokens=33)]+rows[1:]):
        try: validate(as_csv(malformed))
        except ValueError: pass
        else: raise AssertionError("Invalid run accepted")
    bare=[{k:v for k,v in r.items() if k not in QA+GEN} for r in rows]
    s,b,t=summarize(validate(as_csv(bare),True),partial=True,reps=50)
    assert all(math.isnan(r["em"]) for r in s) and len(b)==64
    print("Aggregation checks passed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scores",type=Path,nargs="?")
    p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--partial",action="store_true",help="Ignore all answers. Require complete retrieval runs.")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        selftest()
    if args.scores and args.results:
        results=summarize(validate(read_scores(args.scores),args.partial),args.partial)
        args.results.mkdir(parents=True,exist_ok=True)
        for name,rows in zip(("summary","paired","mcnemar"),results):
            save(args.results/(name+".csv"),rows)
        print("RESULTS", "retrieval" if args.partial else "full", "bootstrap",REPS,"seed",SEED)
        for row in results[0]:
            print("MEAN",row["dataset"],row["method"],row["n"],
                  *[f"{row[k]:.6f}" for k in ("complete","recall","mrr","em","f1")])
    elif not args.self_test:
        p.error("Supply scores and results directories")
