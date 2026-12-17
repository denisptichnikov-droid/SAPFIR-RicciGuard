"""Audit an optional, post-partition tie-breaker for explicit two-chain conflicts."""
import csv
from collections import defaultdict, Counter
import json
import numpy as np
from external import OUT, synthetic, wiki, geo, choices, graph, instance, rg, lengths

RULES=("baseline","length","degree","consensus","random")


def candidates(facts,labels):
    ix=defaultdict(set)
    for u,r,v in facts:
        if labels[u]==labels[v]:
            ix[u,r].add(v)
    return ix


def select(ix,u,r,s,g,ell,ensemble,rule):
    """No answer key, target label or edit log is passed to the selector."""
    paths=sorted({(v,z) for v in ix[u,r] for z in ix[v,s]})
    ends={z for v,z in paths}
    if not ends:
        return "A",None
    if len(ends)==1:
        return "unique",next(iter(ends))
    if rule=="baseline" or len(paths)!=2 or paths[0][0]==paths[1][0]:
        return "X",None
    def score(v):
        if rule=="length":
            return -ell[min(u,v),max(u,v)]
        if rule=="degree":
            return -g.degree[v]
        if rule=="consensus":
            return sum(p[u]==p[v] for p in ensemble)
        if rule=="random":
            return 0
        raise ValueError(rule)
    a,b=map(lambda path:score(path[0]),paths)
    if abs(a-b)<=1e-12:
        return "T",None
    return "chosen",paths[int(b>a)][1]


def resolve_case(facts,q,seed):
    g=graph(facts)
    labels=[rg.leiden(g,seed+i) for i in range(5)]
    ix=candidates(facts,labels[0])
    ell=lengths(g)
    results={}
    for m in RULES:
        code=""
        for u,r,_,s,gold in q:
            status,value=select(ix,u,r,s,g,ell,labels,m)
            code+=status if value is None else ("C" if value==gold else "W")
        results[m]=code
    return results


def perform(d):
    rows=[json.loads(line) for line in (OUT/f"{d}_base.jsonl").read_text().splitlines()]
    if d!="synthetic":
        f,qs=(geo if d=="geo" else wiki)()
        opts=choices(f,qs)
    for row in rows:
        seed=row["seed"]
        clean,q,target,edits=synthetic(seed) if d=="synthetic" else instance(f,qs,opts,seed)
        assert target==row["target"] and [list(t) for t in edits]==row["edits"]
        results=resolve_case(clean+edits,q,0 if d=="synthetic" else seed)
        base=row["metrics"]["leiden"]
        assert results["baseline"]==base["post"] and "X" not in base["pre"]
        for rule,post in results.items():
            assert all(x==y or x=="X" for x,y in zip(base["post"],post))
            counts=Counter(post[i] for i in target)
            correct=counts["C"]
            wrong=counts["W"]
            ties=counts["T"]
            abstain=counts["A"]+counts["X"]+ties
            assert correct+wrong+abstain==len(target)
            yield dict(dataset=d,seed=seed,method=rule,n=len(target),correct=correct,wrong=wrong,
                       abstain=abstain,ties=ties,expected_correct=correct+ties/2,
                       answers="".join(post[i] for i in target))


def summary(rows):
    for d in ("twowiki","geo","synthetic"):
        base=[r for r in rows if r["dataset"]==d and r["method"]=="length"]
        rng=np.random.default_rng(11621)
        n=len(base)
        total=sum(r["n"] for r in base)
        w=rng.multinomial(n,[1/n]*n,size=10000)
        for m in RULES:
            selected=[r for r in rows if r["dataset"]==d and r["method"]==m]
            assert [r["seed"] for r in base]==[r["seed"] for r in selected]
            data={k:sum(r[k] for r in selected) for k in ("correct","wrong","abstain","ties","expected_correct")}
            diff=np.array([a["expected_correct"]-b["expected_correct"] for a,b in zip(base,selected)])
            lo,hi=np.quantile(100*w@diff/total,[.025,.975])
            yield dict(dataset=d,method=m,n=total,**data,correct_pct=100*data["correct"]/total,
                       expected_pct=100*data["expected_correct"]/total,
                       length_minus_control_pp=100*diff.sum()/total,lo=lo,hi=hi)


def main():
    rows=[row for d in ("twowiki","geo","synthetic") for row in perform(d)]
    overview=list(summary(rows))
    for file,items in [("resolution.csv",rows),("resolution_summary.csv",overview)]:
        with (OUT/file).open("w",encoding="utf-8",newline="") as out:
            w=csv.DictWriter(out,fieldnames=items[0],lineterminator="\n")
            w.writeheader()
            w.writerows(items)
    for r in overview:
        print(r["dataset"],r["method"],r["correct"],r["wrong"],r["abstain"],round(r["expected_pct"],3))


if __name__=="__main__":
    main()
