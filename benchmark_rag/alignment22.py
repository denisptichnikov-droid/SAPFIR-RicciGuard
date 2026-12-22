"""Post-hoc sensitivity analysis, with entire graph and weights held fixed.
Shuffle document identities within joint degree classes. No edge-switch chain.
The intervention changes article-to-vertex alignment, not textual retrieval.
"""
from pathlib import Path
from collections import defaultdict
import hashlib
import numpy as np
from route22 import load,anchors,top,pack
from score import retrieval
from emit22 import emit

def connected(G,ids):
    pool=set(ids)
    fringe=[pool.pop()]
    any_edge=any(v in G.edges[u] for u in ids for v in ids if u!=v)
    while fringe:
        u=fringe.pop()
        found=pool.intersection(G.edges[u])
        pool.difference_update(found)
        fringe.extend(found)
    return any_edge,not pool

def main():
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    d=info["dataset"]
    N=len(docs)
    rows=defaultdict(list)
    src=[]; dst=[]; transitions=[]
    for i,edges in enumerate(G.edges):
        key=(G.degree[i],G.incoming[i],sum(e[1] for e in edges.values()))
        rows[key].append(i)
        J=np.array(list(edges),dtype=int)
        src.extend([i]*len(J))
        dst.extend(J)
        w=np.array([v[0] for v in edges.values()])*(1+G.degree[J])**(-.35)
        transitions.append((J,w/w.sum() if len(J) else w))
    blocks=[np.array(group) for group in rows.values() if len(group)>1]
    src,dst=map(np.asarray,(src,dst))
    lookup=np.sort(src*N+dst)
    base=np.array([anchors(G,q["question"],Q[i]@D.T,B[i])[2] for i,q in enumerate(qs)])
    seeds=np.argsort(-base,axis=1,kind="stable")[:,:20]
    assert all(len(g)==1 for q in qs for g in q["support"])
    gold=[[g[0] for g in q["support"]] for q in qs]
    digests=[hashlib.sha256(q["id"].encode()).hexdigest()[:16] for q in qs]
    order=np.argsort(digests)
    z=np.load(Path(__file__).parent/"results22"/"retrieval.npz")
    assert np.array_equal(np.array(digests)[order],z[d+"_qid"])
    def previous(method):
        return z[d+"_values"][list(z["cols"]).index("complete"),list(z["methods"]).index(method)]
    def score(i,ranking):
        k,_=pack(ranking,sizes)
        return retrieval(qs[i],ranking,k)["complete"]
    initial=np.asarray([score(i,js[:5]) for i,js in enumerate(seeds)],dtype=np.uint8)[order]
    assert np.array_equal(initial,previous("anchor"))
    rng=np.random.default_rng(20261222)
    result=[]
    moved=[]
    for repeat in range(100):
        # perm[v] is the document assigned to vertex v. The inverse
        # tells us which vertex to start the walk at for any given document.
        perm=np.arange(N)
        if repeat:
            for g in blocks:perm[g]=rng.permutation(g)
        inv=np.argsort(perm)
        changed=1-np.isin(perm[src]*N+perm[dst],lookup,assume_unique=True).mean()
        moved.append([np.mean(perm!=np.arange(N)),changed])
        out=[]
        for i,seed in enumerate(seeds):
            val=np.zeros(N)
            for u in seed:
                js,w=transitions[inv[u]]
                if len(js):val[perm[js]]+=base[i,u]*w
            val+=base[i]
            best=[]
            for _ in range(5):
                j=int(np.argmax(val))
                best.append(j)
                val[j]=-1.
            out.append((score(i,best),*connected(G,inv[gold[i]])))
        data=np.asarray(out,dtype=np.uint8)[order]
        if not repeat:assert np.array_equal(data[:,0],previous("weighted"))
        result.append(data)
        if not repeat or repeat%10==9:print("CONTROL",d,repeat,changed,data.mean(0))
    path=Path(d+"-alignment.npz")
    np.savez_compressed(path,values=np.stack(result),moved=moved,fields=["complete","any","connected"],
                        qids=np.array(digests)[order],num_arcs=len(src),classes=len(rows))
    emit(path)

if __name__=="__main__":
    main()
