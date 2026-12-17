"""External fact graphs, symbolic chains and document-pair evaluation.
Run stages in order. Intermediate geometry is cached locally under build/.
"""
import argparse
from collections import defaultdict, Counter
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import time

import networkx as nx
import numpy as np
import ricciguard as rg
from conflicts import variants
from toy_qa import build, parse

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
OUT=ROOT/"results"/"external"
CACHE=ROOT/"build"/"external"
VERSION=hashlib.sha256((ROOT/"ricciguard.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()
SEEDS=range(501,517)
T=48
EVALSETS=("twowiki","geo","hotpot","synthetic")


def wiki():
    rows=[json.loads(line) for line in (DATA/"twowiki"/"evidence.jsonl").read_text().splitlines()]
    triples={(u,r,v) for _,_,_,ts in rows for u,r,v in ts}
    queries=[]
    for _,qid,ok,ts in rows:
        if ok:
            (u,r,v),(x,s,z)=ts
            assert v==x
            queries.append((u,r,v,s,z))
    assert len(rows)==len({r[1] for r in rows})==488 and len(queries)==227
    return sorted(triples),queries


def geo():
    raw=json.loads((DATA/"geo"/"geography.json").read_text(encoding="utf-8"))
    triples=set()
    queries=[]
    ids={}
    def idx(s):
        return ids.setdefault(s,len(ids))
    for row in raw:
        u=idx("c_"+row["country"])
        v=idx("s_"+row["subregion"])
        w=idx("r_"+row["region"])
        triples.update([(u,"area",v),(v,"region",w)])
        for c in row["borders"]:
            x=idx("c_"+c)
            triples.add((min(u,x),"border",max(u,x)))
        queries.append((u,"area",v,"region",w))
    assert len(raw)==247 and len(triples)==585
    return sorted(triples),queries


def graph(facts):
    return rg.unit_graph(nx.Graph((u,v) for u,_,v in facts))


def choices(facts,queries):
    g=graph(facts)
    ix=defaultdict(set)
    for u,r,v in facts:
        ix[u,r].add(v)
    options={}
    for i,(u,r,v,s,z) in enumerate(queries):
        available=sorted({w for _,p,w,q,t in queries if (p,q)==(r,s) and t!=z
                          and w not in g[u] and w!=u and len(ix[w,s])==1})
        if available:
            options[i]=available
    return options


def instance(facts,queries,options,seed):
    rng=random.Random(seed)
    perm=sorted(graph(facts))
    rng.shuffle(perm)
    mapping=dict(zip(sorted(perm),perm))
    clean=[(mapping[u],r,mapping[v]) for u,r,v in facts]
    q=[(mapping[u],r,mapping[v],s,mapping[z]) for u,r,v,s,z in queries]
    targets=sorted(rng.sample(sorted(options),T))
    edits=[(q[i][0],q[i][1],mapping[rng.choice(options[i])]) for i in targets]
    assert len(graph(clean+edits).edges)==len(graph(clean).edges)+T
    return clean,q,targets,edits


def synthetic(seed):
    docs,_,_=variants(seed)
    clean=build(docs["clean"])[1]
    sites={u:v for u,r,v in [(s,p,o) for p,s,o in clean] if r=="site"}
    clean=[(u,r,v) for r,u,v in clean[:-10]]
    q=[(u,r,v,"site",sites[v]) for u,r,v in clean if r=="made"]
    added=[(u,r,v) for r,u,v in map(parse,docs["between"][-10:])]
    assert all(q[i][0]==e[0] for i,e in enumerate(added))
    return clean,q,list(range(10)),added


def statuses(facts,queries,p):
    ix=defaultdict(set)
    for u,r,v in facts:
        if p is None or p[u]==p[v]:
            ix[u,r].add(v)
    results=""
    for u,r,_,s,z in queries:
        answers={w for v in ix[u,r] for w in ix[v,s]}
        results+=("A" if not answers else "X" if len(answers)>1 else "C" if z in answers else "W")
    return results


def lengths(g):
    key=hashlib.sha256(json.dumps([VERSION,sorted(g),sorted(g.edges)]).encode()).hexdigest()
    path=CACHE/(key+".json")
    if path.exists():
        values=json.loads(path.read_text())
        assert len(values)==g.number_of_edges() and all(x>0 for x in values)
        return dict(zip(sorted(g.edges),values))
    result=rg.evolve(g,steps=10)[1]
    CACHE.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps([result[e] for e in sorted(g.edges)]))
    return result


def partitions(g,seed,stage):
    l=lengths(g)
    if stage=="base":
        base=rg.leiden(g,seed)
        result={"leiden":base,"flow":rg.cut(g,l,len(set(base.values())))}
    else:
        from external_models import alternatives
        result=alternatives(g,l,seed,stage)
    for p in result.values():
        assert set(p)==set(g)
    return result


def evaluate_chains(dataset,stage):
    if dataset!="synthetic":
        f,qs=(wiki if dataset=="twowiki" else geo)()
        opts=choices(f,qs)
        print(dataset,len(qs),"questions,",len(opts),"eligible,",len(graph(f)),"nodes,",
              nx.number_connected_components(graph(f)),"components",flush=True)
    for seed in range(42001,42065) if dataset=="synthetic" else SEEDS:
        clean,q,target,edits=synthetic(seed) if dataset=="synthetic" else instance(f,qs,opts,seed)
        edited=clean+edits
        assert set(statuses(clean,q,None))=={"C"}
        assert all(statuses(edited,q,None)[i]=="X" for i in target)
        start=0 if dataset=="synthetic" else seed
        pc=partitions(graph(clean),start,stage)
        pe=partitions(graph(edited),start,stage)
        row=dict(seed=seed,target=target,edits=edits,metrics={})
        for method in pc:
            before,after=pc[method],pe[method]
            row["metrics"][method]=dict(pre=statuses(clean,q,before),post=statuses(edited,q,after),
                  k0=len(set(before.values())),k1=len(set(after.values())),
                  passed=sum(after[u]==after[v] for u,_,v in edits))
        yield row


def doc_metric(labels,positive):
    i,j=positive
    hit=int(labels[i]==labels[j])
    other=(sum(labels[a]==labels[b] for a,b in combinations(range(10),2))-hit)/44
    return dict(hit=hit,background=other,lift=hit-other,k=len(set(labels.values())))


def evaluate_documents(stage):
    raw=json.loads((DATA/"hotpot"/"graphs.json").read_text(encoding="utf-8"))
    for number,d in enumerate(raw):
        assert len(d["nodes"])==10 and len(set(d["positive"]))==2
        for k in (2,1,3):
            rng=random.Random(8000+number)
            perm=list(range(10))
            rng.shuffle(perm)
            pos=[perm[x] for x in d["positive"]]
            g=nx.Graph()
            g.add_nodes_from(range(10))
            g.add_edges_from((perm[u],perm[v]) for u,v in d["edges" if k==2 else "edges"+str(k)])
            g=rg.unit_graph(g)
            choices2=[(u,v) for u in pos for v in range(10) if v not in pos and not g.has_edge(u,v)]
            edit=rng.choice(choices2) if choices2 else None
            h=g.copy()
            if edit:
                h.add_edge(*edit)
            before=partitions(g,8000+number,stage)
            after=partitions(rg.unit_graph(h),8000+number,stage)
            row=dict(id=d["id"],k=k,positive=pos,added=edit,edges=g.number_of_edges(),metrics={})
            for m,p in before.items():
                z=after[m]
                row["metrics"][m]=dict(pre=doc_metric(p,pos),post=doc_metric(z,pos),
                                      passed=int(z[edit[0]]==z[edit[1]]) if edit else None)
            yield row


def run(dataset,stage):
    OUT.mkdir(exist_ok=True,parents=True)
    gen=evaluate_documents(stage) if dataset=="hotpot" else evaluate_chains(dataset,stage)
    t=time.perf_counter()
    rows=[]
    for i,r in enumerate(gen,1):
        rows.append(json.dumps(r,separators=(",",":"),sort_keys=True))
        if i in (1,4,8,16,32,64,128,256):
            print(dataset,stage,i,"elapsed",round(time.perf_counter()-t,1),flush=True)
    (OUT/(dataset+"_"+stage+".jsonl")).write_text("\n".join(rows)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",choices=EVALSETS)
    parser.add_argument("stage",choices=["base","math","hybrid"],default="base",nargs="?")
    args=parser.parse_args()
    run(args.dataset,args.stage)
