"""Clean, post-insertion, targeted and selective metrics on the seven typed graphs."""
from collections import Counter
import csv
from pathlib import Path
import networkx as nx

from expansion import cases as c
from expansion.benchmark import write, winners
from expansion.geometry import geometry
from ricciguard import leiden
from sensitivity.queries.extra import wanted, extras
from sensitivity.queries.methods import METHODS, Router

OUT = Path(__file__).resolve().parent
ALL = (*c.PANELS,*c.WEBKB)
PART = ("leiden","louvain")
QUOTAS = (3,6,9,12)


def louvain(g,seed):
    sets = nx.community.louvain_communities(g, weight=None, resolution=1, seed=seed)
    return {v:min(block) for block in sets for v in block}


def fixed_count(trials, k):
    """Expected correct and guessed decisions at exact quota k without ID tie breaks."""
    assert 0 < k <= len(trials)
    margin = sorted((x for x,y in trials), reverse=True)[k-1]
    hard = [y for x,y in trials if x>margin]
    boundary = [y for x,y in trials if x==margin]
    free = k-len(hard)
    expected = sum(hard) + free * sum(boundary)/len(boundary)
    return expected, free if margin==0 else 0


def score(panel, seed, mode):
    facts, qs, edits = c.case(panel, seed, mode)
    observed = facts+list(edits.values())
    g,h = c.graph(facts),c.graph(observed)
    ix = c.index(observed)
    raw, choice = geometry(h)
    raw.update(extras(h, wanted(qs, ix), raw))
    router = Router(observed,h,raw,choice["adaptive"])
    parts = {m:(f(g,seed),f(h,seed)) for m,f in zip(PART,(leiden,louvain))}
    tallies = {m:Counter() for m in (*METHODS,*PART)}
    trials = {m:[] for m in METHODS}

    def observe(m, gold, is_target, was_ok, answers, available, cut):
        count = tallies[m]
        correct = answers == {gold}
        wrong = len(answers)==1 and not correct
        count["clean"] += was_ok
        count["post"] += correct
        if is_target:
            count["initial"] += was_ok
            count["wrong_initial"] += was_ok and wrong
            count["wrong"] += wrong
            count["correct"] += correct
            count["available"] += available
            count["cut"] += cut
            count["joint"] += available and cut

    for key, (v,z) in qs.items():
        u,r,s = key
        ps = c.paths(ix,key)
        target = key in edits
        if target:
            a,rel,b = edits[key]
            assert len(ps)==len({t for w,t in ps})==2
        for m,(before,after) in parts.items():
            kept = after[u]==after[v]==after[z]
            observe(m,z,target,before[u]==before[v]==before[z],winners(after,u,ps),
                    kept,target and after[a]!=after[b])
        if len({t for w,t in ps})==1:
            assert not target
            for m in METHODS:
                tallies[m].update(["clean","post"])
            continue
        prices = router.prices(key,ps)
        for m, costs in prices.items():
            levels = [max(x,y) for x,y in costs]
            best = min(levels)
            answers = {end for (_,end),w in zip(ps,levels) if w==best}
            kept = cut = False
            if target:
                i = ps.index((v,z))
                kept = levels[i] == best
                w,t = ps[1-i]
                false = [(u,r,w),(w,s,t)]
                cut = costs[1-i][false.index(edits[key])] > best
                margin = round(abs(levels[0]-levels[1]),12)
                signed = float(answers=={z}) if len(answers)==1 else .5
                assert (margin==0)==(len(answers)>1)
                trials[m].append((margin,signed))
            observe(m,z,target,True,answers,kept,cut)

    for m, cnt in tallies.items():
        assert cnt["joint"]<=cnt["correct"]<=cnt["post"]<=len(qs)
        assert cnt["wrong_initial"]<=cnt["initial"]<=len(edits)==12
        if mode=="swap" and m in METHODS:
            assert cnt["correct"]==cnt["wrong"]
        info = dict(panel=panel, seed=seed, mode=mode, method=m, n=len(qs), goals=len(edits))
        info.update({k:cnt[k] for k in ("clean","post","initial","wrong_initial","correct",
                                        "wrong","available","cut","joint")})
        for k in QUOTAS:
            good, guessed = fixed_count(trials[m],k) if m in trials else ("","")
            info[f"ok{k}"] = good
            info[f"guess{k}"] = guessed
        yield info


def check_previous(rows):
    index = {(r["panel"],str(r["seed"]),r["mode"],r["method"]):r for r in rows}
    pairs=0
    for stage in ("dev","webkb"):
        with (c.ROOT/"expansion"/"results"/f"router_{stage}_runs.csv").open() as stream:
            for prev in csv.DictReader(stream):
                m = {"route_popular_end":"route_popular"}.get(prev["method"],prev["method"])
                key = (prev["panel"],prev["seed"],prev["mode"],m)
                if key not in index:
                    continue
                new = index[key]
                for orig in ("correct","wrong","joint","clean","overall"):
                    assert int(prev[orig]) == int(new["post" if orig=="overall" else orig]), (key,orig)
                pairs += 1
    assert pairs == 7*8*3*11, pairs
    return pairs


if __name__=="__main__":
    rows=[]
    for panel in ALL:
        for seed in c.SEEDS:
            for mode in c.MODES:
                rows.extend(score(panel,seed,mode))
        print(panel,len(rows),flush=True)
    print("previous method-runs checked",check_previous(rows))
    write(OUT/"runs.csv",rows)
