"""v0.4.0. Generate paired predictions and edge-level metrics, including all K."""
from pathlib import Path
import argparse
import hashlib
import json
import random
import time
import networkx as nx
import external as ex
import ricciguard as rg
from multiscale import multiscale, NAMES
import multi_metrics

OUT=ex.OUT.parent/"multiscale"
DATASETS=("twowiki","geo","hotpot","hubs")
METHODS=("leiden","flow",*NAMES,"betweenness","jaccard","common")
VERSION=hashlib.sha256(Path(__file__).with_name("multiscale.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def pair(u,v):
    return min(u,v),max(u,v)


def scaled(g):
    key=hashlib.sha256(json.dumps([VERSION,sorted(g),sorted(g.edges)]).encode()).hexdigest()
    path=ex.ROOT/"build"/"multi"/(key+".json")
    keys=sorted(g.edges)
    if path.exists():
        a=json.loads(path.read_text())
        assert len(a)==6 and all(len(row)==len(keys) for row in a)
        return {k:dict(zip(keys,row)) for k,row in zip(NAMES,a)}
    scores=multiscale(g)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps([[scores[k][e] for e in keys] for k in NAMES]))
    return scores


def score(g,hub,*,flow_lengths=None):
    if flow_lengths is not None:
        dist=flow_lengths
    elif hub:
        from bridge_fast import evolve
        dist=evolve(g)[1]
    else:
        dist=ex.lengths(g)
    out={"flow":dist,**scaled(g)}
    adj={u:set(g[u]) for u in g}
    out["common"]={(u,v):-len(adj[u]&adj[v]) for u,v in g.edges}
    out["jaccard"]={(u,v):value/len(adj[u]|adj[v]) for (u,v),value in out["common"].items()}
    # Unnormalised edge betweenness has the same order as global normalisation.
    # Work component by component to avoid quadratic overhead on disconnected graphs.
    bc={}
    for c in nx.connected_components(g):
        if len(c)<2:
            continue
        block=g.subgraph(c)
        if block.number_of_edges()==len(c)-1:
            size=dict.fromkeys(c,1)
            for u,v in reversed(list(nx.bfs_edges(block,min(c)))):
                bc[pair(u,v)]=size[v]*(len(c)-size[v])
                size[u]+=size[v]
        else:
            bc.update({pair(*e):a for e,a in nx.edge_betweenness_centrality(block,normalized=False).items()})
    out["betweenness"]=bc
    return out


def hubs(facts):
    rows=[json.loads(line) for line in (ex.DATA/"heldwiki"/"evidence.jsonl").read_text().splitlines()]
    mp=dict(json.loads((ex.DATA/"heldwiki"/"overlap.json").read_text()))
    offset=max(ex.graph(facts))+1
    return sorted(set(facts)|{(mp.get(u,u+offset),r,mp.get(v,v+offset)) for *_,ts in rows for u,r,v in ts})


def chain_cases(name, *, seeds=None, options=None):
    ishub=name=="hubs"
    f,qs=(ex.geo if name=="geo" else ex.wiki)()
    opts=ex.choices(f,qs) if options is None else options
    if ishub:
        ext=hubs(f)
    for seed in (ex.SEEDS if seeds is None else seeds):
        clean,q,ids,extra=ex.instance(f,qs,opts,seed)
        if ishub:
            rng=random.Random(seed)
            oldids=sorted(ex.graph(f))
            perm=oldids.copy()
            rng.shuffle(perm)
            mp=dict(zip(oldids,perm))
            new=sorted(set(ex.graph(ext))-set(oldids))
            shuffled=new.copy()
            rng.shuffle(shuffled)
            mp.update(zip(new,shuffled))
            clean=[(mp[a],r,mp[b]) for a,r,b in ext]
        g=ex.graph(clean)
        h=ex.graph(clean+extra)
        inserts={pair(u,v) for u,_,v in extra}
        support={e for u,r,v,s,z in (q[i] for i in ids) for e in (pair(u,v),pair(v,z))}
        assert len(inserts)==len(ids)==len(h.edges)-len(g.edges)
        assert all(g.has_edge(*e) for e in support)
        assert set(ex.statuses(clean,q,None))=={"C"}
        raw=ex.statuses(clean+extra,q,None)
        assert all(raw[i]=="X" for i in ids)
        def predict(p,post):
            return ex.statuses(clean+extra if post else clean,q,p)
        yield seed,g,h,inserts,support,ids,predict,dict(edits=extra)


def docs():
    raw=json.loads((ex.DATA/"hotpot"/"graphs.json").read_text(encoding="utf-8"))
    for j,d in enumerate(raw):
        seed=8000+j
        rng=random.Random(seed)
        perm=list(range(10))
        rng.shuffle(perm)
        pos=[perm[x] for x in d["positive"]]
        g=nx.Graph()
        g.add_nodes_from(range(10))
        g.add_edges_from((perm[u],perm[v]) for u,v in d["edges"])
        g=rg.unit_graph(g)
        choices=[(u,v) for u in pos for v in range(10) if v not in pos and not g.has_edge(u,v)]
        edit=rng.choice(choices)
        h=g.copy()
        h.add_edge(*edit)
        def predict(p,post):
            return "C" if p[pos[0]]==p[pos[1]] else "A"
        yield seed,g,rg.unit_graph(h),{pair(*edit)},{pair(*pos)},[0],predict,dict(id=d["id"],added=edit,positive=pos)


def structure(g):
    return dict(n=len(g),m=len(g.edges),components=nx.number_connected_components(g),
                bridges=sum(1 for _ in nx.bridges(g)),degree=max(dict(g.degree).values()))


def compress(curve):
    """Keep initial state, then only k where one of the two integer counts changes."""
    return [t for i,t in enumerate(curve) if i==0 or t[1:]!=curve[i-1][1:] or i==len(curve)-1]


def result(name,case):
    seed,g,h,insert,sup,ids,predict,info=case
    pre=rg.leiden(g,seed)
    post=rg.leiden(h,seed)
    k0,k1=len(set(pre.values())),len(set(post.values()))
    s0=score(g,name=="hubs")
    s1=score(h,name=="hubs")
    origins={v:i for i,c in enumerate(nx.connected_components(g)) for v in c}
    row=dict(seed=seed,target=ids,extra=info,original=structure(g),edited=structure(h),
             inserts=sorted(insert),supports=sorted(sup),support_edges=sum(h.has_edge(*e) for e in sup),
             cross=sum(origins[u]!=origins[v] for u,v in insert),k0=k0,k1=k1,metrics={})
    for method in METHODS:
        if method=="leiden":
            a,b=pre,post
            auc=dict(all=None,support=None)
            curve=[]
        else:
            a=rg.cut(g,s0[method],k0)
            b,auc,curve=multi_metrics.evaluate(h,s1[method],insert,sup,k1)
            assert len(set(b.values()))==k1
        passed=sum(b[u]==b[v] for u,v in insert)
        broken=sum(b[u]!=b[v] for u,v in sup)
        if curve:
            assert curve[k1-curve[0][0]]==(k1,passed,broken)
        vals=dict(auc=auc,passed=passed,broken=broken,curve=compress(curve),
                  pre=predict(a,False),post=predict(b,True))
        if name=="hotpot":
            vals.update(pre_lift=ex.doc_metric(a,info["positive"])["lift"],
                        post_lift=ex.doc_metric(b,info["positive"])["lift"])
        row["metrics"][method]=vals
    return row


def verify(row,prev,name):
    for method in ("flow","leiden"):
        new,old=row["metrics"][method],prev["metrics"][method]
        assert new["passed"]==old["passed"]
        if name=="hotpot":
            assert row["extra"]["id"]==prev["id"]
            assert list(row["extra"]["added"])==list(prev["added"])
            for state in ("pre","post"):
                assert int(new[state]=="C")==old[state]["hit"]
                assert abs(new[state+"_lift"]-old[state]["lift"])<1e-12
        else:
            assert row["target"]==prev["target"]
            assert [list(t) for t in row["extra"]["edits"]]==prev["edits"]
            assert all(new[t]==old[t] for t in ("pre","post"))
            assert all(row[t]==old[t] for t in ("k0","k1"))


def run(name):
    start=time.perf_counter()
    OUT.mkdir(exist_ok=True,parents=True)
    if name!="hubs":
        baseline=ex.OUT/f"{name}_base.jsonl"
        if not baseline.exists():
            ex.run(name,"base")
        prev=[json.loads(line) for line in baseline.read_text().splitlines()]
        if name=="hotpot":
            prev=[r for r in prev if r["k"]==2]
    records=[]
    for j,case in enumerate(docs() if name=="hotpot" else chain_cases(name)):
        row=result(name,case)
        if name!="hubs":
            verify(row,prev[j],name)
        records.append(json.dumps(row,separators=(",",":"),sort_keys=True))
        print(name,j+1,round(time.perf_counter()-start,2),flush=True)
    assert len(records)==(106 if name=="hotpot" else 16)
    (OUT/f"{name}.jsonl").write_text("\n".join(records)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("datasets",nargs="*")
    for d in p.parse_args().datasets or DATASETS:
        assert d in DATASETS
        run(d)
