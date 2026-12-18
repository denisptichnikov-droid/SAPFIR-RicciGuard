"""Sensitivity only. Use integer times before snapping to the common grid."""
from collections import Counter
import math
import sys

from expansion import cases as c
from expansion.benchmark import write
from mixing.inputs import ALL,CACHE,HERE,load
from mixing.queries import read,select
from mixing.rules import RULES
from sensitivity.queries.extra import subset,wanted


def batch(panel,seed,facts,questions):
    edits = c.batches(facts,questions,seed)["second"]
    obs = facts + list(edits.values())
    graph,ix = c.graph(obs),c.index(obs)
    info = select(graph)
    # All targeted questions in each second-position run share one component.
    assert len({info[u]["component"] for u,r,s in edits})==1
    stats = info[next(iter(edits))[0]]
    times = {m:math.ceil(round(stats["t_"+k],11)-.5)
             for m,k in zip(RULES,("rel","mix","contrast","slowgap"),strict=True)}
    raw = subset(graph,wanted(edits,ix),sorted(set(times.values())))
    for m,t in times.items():
        d = raw[t]
        tally = Counter()
        for key in edits:
            u,r,s = key
            v,gold = questions[key]
            ps = c.paths(ix,key)
            assert len(ps)==2 and all(w==v for w,_ in ps)
            other, = [z for w,z in ps if z!=gold]
            first = d[c.pair(u,v)]
            margin = max(first,d[c.pair(v,other)])-max(first,d[c.pair(v,gold)])
            tally["correct"] += margin>0
            tally["wrong"] += margin<0
            tally["stable"] += int(margin>1e-8)-int(margin< -1e-8)
        yield dict(panel=panel,seed=seed,method=m,t=t,**tally)


if __name__=="__main__":
    if len(sys.argv)>1:
        offset,stride = map(int,sys.argv[1:])
        rows = []
        for p in ALL[offset::stride]:
            f,q = load(p)
            for s in c.SEEDS:
                rows.extend(batch(p,s,f,q))
            print(p,flush=True)
        CACHE.mkdir(parents=True,exist_ok=True)
        write(CACHE/f"offgrid{offset}.csv",rows)
    else:
        rows = [r for i in range(2) for r in read(CACHE/f"offgrid{i}.csv")]
        assert len(rows)==len(ALL)*len(c.SEEDS)*len(RULES)
        write(HERE/"offgrid.csv",rows)
