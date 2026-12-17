"""NetEaseCrowd, unchanged annotations. See HYBRID4_PROTOCOL.md, commit 3a9fdfe."""
from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
from math import fsum
import numpy as np
import external as ex

OUT = ex.ROOT / "results" / "hybrid4"
WIDTH = 40
METHODS = ("all_votes", "leiden", "leiden_flow")
VIEWS = ("all", "disagreement", "unanimous")


def load():
    src = json.loads((ex.DATA/"crowd"/"labels.json").read_text(encoding="utf-8"))
    seen = set()
    truth = {}
    votes = []
    for item, worker, a, key in src:
        assert 0 <= item < 1000 and 0 <= worker < 158 and a in (0,1,2) and key in (0,1,2)
        assert (item,worker) not in seen and truth.setdefault(item,key) == key
        seen.add((item,worker))
        votes.append((item,worker,a))
    assert len(votes) == 6007 and list(truth) == sorted(truth) == list(range(1000))
    assert all(v[0] <= w[0] for v,w in zip(votes,votes[1:]))
    return votes, truth


def leaders(ballots):
    counts = Counter(ballots)
    high = max(counts.values(),default=0)
    return sorted(a for a,n in counts.items() if n==high)


def decide(kept):
    """kept is an iterable of (answer, flow length) pairs. No target label."""
    buckets = defaultdict(list)
    for answer, distance in kept:
        buckets[answer].append(distance)
    top = leaders(a for a,_ in kept)
    means = {a:fsum(buckets[a])/len(buckets[a]) for a in top}
    if not top:
        return [], None, {}
    best = min(means.values())
    winners = [a for a in top if means[a] <= best + 1e-12]
    return top, winners[0] if len(winners)==1 else None, means


def predict(block, votes):
    """Build the graph exclusively from observed annotations, one edge per vote."""
    index = defaultdict(list)
    edges = []
    for u,w,a in votes:
        v = 1000 + 3*w + a
        index[u].append((v,a))
        edges.append((u,"vote",v))
    assert sorted(index) == list(range(block*WIDTH, (block+1)*WIDTH))
    g = ex.graph(edges)
    assert len(g.edges)==len(votes)
    groups = ex.rg.leiden(g,18000+block)
    ell = ex.lengths(g)
    for i, ballots in sorted(index.items()):
        keep = [(a,ell[i,v]) for v,a in ballots if groups[i]==groups[v]]
        top, choice, means = decide(keep)
        raw = [a for _,a in ballots]
        global_top = leaders(raw)
        plurality = global_top[0] if len(global_top)==1 else None
        local = top[0] if len(top)==1 else None
        assert local is None or choice == local
        assert choice is None or choice in top
        yield dict(block=block, item=i, votes=len(raw), retained=len(keep),
                   distinct=len(set(raw)), leaders=top, mean_lengths=means,
                   all_votes=plurality, leiden=local, leiden_flow=choice)


def evaluate(rows, truth, weights, view):
    """Expected extra correct answers vs random choice only on resolved ties."""
    cases = [r for r in rows if view=="all" or (view=="disagreement")==bool(r["distinct"]>1)]
    n = len(cases)
    tally = np.zeros((25,2),dtype=np.int64)
    by_method = {}
    for method in METHODS:
        c = sum(r[method]==truth[r["item"]] for r in cases)
        a = sum(r[method] is None for r in cases)
        by_method[method] = (c,n-c-a,a)
    top_ties = Counter(len(r["leaders"]) for r in cases)
    extra_correct = 0
    resolved = 0
    for r in cases:
        t = r["block"]
        tally[t,0] += 1
        if r["leiden"] is not None or r["leiden_flow"] is None:
            continue
        top = r["leaders"]
        assert len(top) in (2,3)
        y = truth[r["item"]]
        resolved += 1
        extra_correct += int(r["leiden_flow"]==y)
        # One sixth is an exact common unit for half and third credits.
        tally[t,1] += 6*int(r["leiden_flow"]==y) - (6//len(top))*int(y in top)
    base_c, base_w, base_a = by_method["leiden"]
    full_c, full_w, full_a = by_method["leiden_flow"]
    assert full_c==base_c+extra_correct and full_a==base_a-resolved
    control = full_c - int(tally[:,1].sum())/6
    resample = weights @ tally
    valid = resample[:,0]>0
    boot = 100 * resample[valid,1] / (6*resample[valid,0])
    lo,hi = np.quantile(boot,[.025,.975])
    out = dict(view=view, n=n, absent=top_ties[0], tied_2=top_ties[2], tied_3=top_ties[3],
               resolved=resolved, extra_correct=extra_correct, extra_wrong=full_w-base_w,
               matched_expected_correct=control, matched_expected_pct=100*control/n,
               delta_pp=100*int(tally[:,1].sum())/(6*n), lo=lo, hi=hi)
    for method,(c,w,a) in by_method.items():
        out.update({method+"_correct":c,method+"_wrong":w,method+"_abstain":a,method+"_pct":100*c/n})
    return out


def main():
    votes,truth = load()
    rows = []
    for block, cases in groupby(votes,key=lambda v:v[0]//WIDTH):
        rows.extend(predict(block,list(cases)))
        print("NetEaseCrowd block",block+1,flush=True)
    assert len(rows)==len(truth)==1000
    assert sum(r["distinct"]>1 for r in rows)==748
    weights = np.random.default_rng(312).multinomial(25,[1/25]*25,size=10000)
    stats = [evaluate(rows,truth,weights,view) for view in VIEWS]
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"crowd.csv").open("w",encoding="utf-8",newline="") as out:
        wr = csv.DictWriter(out,fieldnames=stats[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(stats)
    with (OUT/"crowd_predictions.jsonl").open("w",encoding="utf-8",newline="\n") as out:
        for r in rows:
            out.write(json.dumps(r,separators=(",",":"),sort_keys=True)+"\n")
    print((OUT/"crowd.csv").read_text())


if __name__=="__main__":
    main()
