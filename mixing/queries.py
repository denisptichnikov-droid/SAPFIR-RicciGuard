"""Frozen two-hop protocol. Gold enters the evaluation, never the selector."""
from collections import Counter, defaultdict
import csv

import networkx as nx

from expansion import cases as c
from expansion.benchmark import write
from mixing.inputs import ALL, HERE, OLD, load
from mixing.rules import TIMES, RULES, describe, nearest
from mixing.transport import measures, wanted
from scale_choice import choose_time
from sensitivity.queries.evaluate import fixed_count

SENS = dict(mix_quarter=.25,mix_half=.5,mix_double=2,mix_quad=4)
FIXED = tuple("t"+str(t) for t in TIMES)
METHODS = ("subjects", *FIXED, "legacy", *RULES, *SENS, "tv_mix", "tv_contrast",
           *("tv"+str(t) for t in TIMES))


def select(graph):
    """No clean graph, target IDs, question relations or truth needed."""
    legacy = choose_time(graph)
    info = {}
    for block in nx.connected_components(graph):
        if len(block)<2:
            continue
        row = describe(graph.subgraph(block))
        row.update(legacy=legacy,component=min(block))
        row.update({name:nearest(f*row["t_mix"]) for name,f in SENS.items()})
        for v in block:
            info[v] = row
    return info


def costs(row):
    return {**{f"t{t}":("w1",t) for t in TIMES},
            **{rule:("w1",row[rule]) for rule in ("legacy",*RULES,*SENS)},
            "tv_mix":("tv",row["mix"]), "tv_contrast":("tv",row["contrast"]),
            **{f"tv{t}":("tv",t) for t in TIMES}}


def evaluate(panel,seed,facts,qs,edits,mode):
    obs = facts + list(edits.values())
    g,ix = c.graph(obs),c.index(obs)
    info = select(g)
    needed = wanted(qs,ix)
    raw = measures(g,needed) if needed else {}
    subjects = defaultdict(set)
    for u,r,v in obs:
        subjects[r,v].add(u)
    counts = {m:Counter() for m in METHODS}
    trials = {m:[] for m in METHODS}
    components = Counter()
    for key,(v,z) in qs.items():
        u,r,s = key
        ps = c.paths(ix,key)
        if len({end for w,end in ps})==1:
            assert key not in edits
            for cnt in counts.values():
                cnt["post"]+=1
            continue
        shared = len({w for w,end in ps})==1
        if key in edits:
            assert len(ps)==2 and shared==(mode=="second")
            components[info[u]["component"]]+=1
        basic = [len(subjects[r,w]) for w,end in ps]
        prices = dict.fromkeys(METHODS,basic)
        if shared:
            for m,rule in costs(info[u]).items():
                d = raw[rule]
                prices[m] = [max(d[c.pair(u,w)],d[c.pair(w,end)]) for w,end in ps]
        for m,levels in prices.items():
            price = min(levels)
            answers = {end for (_,end),w in zip(ps,levels,strict=True) if w==price}
            ok = answers=={z}
            cnt = counts[m]
            cnt["post"]+=ok
            if key in edits:
                assert (v,z) in ps
                margin = round(abs(levels[0]-levels[1]),12)
                assert (margin==0)==(len(answers)>1)
                cnt["correct"]+=ok
                cnt["wrong"]+=len(answers)==1 and not ok
                cnt["stable"]+=(1 if ok else -1) if margin>1e-8 else 0
                trials[m].append((margin,float(ok) if margin else .5))
    assert len(edits)==12 and sum(components.values())==12
    scales = [dict(panel=panel,seed=seed,mode=mode,targets=n,**info[anchor])
              for anchor,n in sorted(components.items())]
    for m,cnt in counts.items():
        assert len(trials[m])==12
        cnt["ok6"],cnt["guess6"] = fixed_count(trials[m],6)
    return counts, scales


def batch(panel,seed,facts,qs):
    plans = c.batches(facts,qs,seed)
    assert plans["first"].keys()==plans["second"].keys()
    left,a = evaluate(panel,seed,facts,qs,plans["first"],"first")
    right,b = evaluate(panel,seed,facts,qs,plans["second"],"second")
    rows = []
    for m in METHODS:
        x,y = left[m],right[m]
        for k in ("correct","wrong","stable"):
            assert x[k]==left["subjects"][k]
        rows.append(dict(panel=panel,seed=seed,method=m,n=len(qs),
                         first_ok=x["correct"],first_bad=x["wrong"],first_post=x["post"],
                         second_ok=y["correct"],second_bad=y["wrong"],second_post=y["post"],
                         stable=x["stable"]+y["stable"],ok6=y["ok6"],guess6=y["guess6"]))
    return rows,a+b


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def regress(rows):
    by_key = {(r["panel"],int(r["seed"]),r["method"]):r for r in rows}
    previous = c.ROOT/"sensitivity"/"queries"
    matches = 0

    def check(row,method,mode):
        nonlocal matches
        new = by_key[row["panel"],int(row["seed"]),method]
        for col,suffix in (("correct","ok"),("wrong","bad"),("post","post")):
            assert int(row[col])==int(new[mode+"_"+suffix]),(row,method,col)
        if mode=="second":
            assert abs(float(row["ok6"])-float(new["ok6"]))<1e-9
        matches+=1

    names = {"route_"+m:m for m in (*FIXED,"tv16")}
    names.update(subjects="subjects",route_adaptive="legacy")
    for row in read(previous/"runs.csv"):
        if row["mode"]!="swap" and row["method"] in names:
            check(row,names[row["method"]],row["mode"])
    for row in read(previous/"long_runs.csv"):
        m = ("t" if row["kind"]=="w1" else "tv")+row["t"]
        if m in METHODS:
            check(row,m,"second")
    assert matches == len(OLD)*len(c.SEEDS)*(2*11+11),matches
    return matches


if __name__=="__main__":
    data,groups = [],[]
    for name in ALL:
        f,q = load(name)
        for seed in c.SEEDS:
            rows,scales = batch(name,seed,f,q)
            data.extend(rows)
            groups.extend(scales)
        print(name,len(q),flush=True)
    print("previous records reproduced",regress(data))
    write(HERE/"runs.csv",data)
    write(HERE/"components.csv",groups)
