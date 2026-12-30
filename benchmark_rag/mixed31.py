"""A new mixed-index comparison, using the deployed inference classes."""
import sys,json,time
from pathlib import Path
import numpy as np
from base import data
from bank31 import key,digest
from route22 import pack
from retrieve31 import Index
from pair26 import Index as Prev
from summary23 import cluster
from score import retrieval
from emit22 import emit

def run(j,n):
    docs,qs,meta=data()
    chunks=[dict(np.load(f'part{i}.npz')) for i in [0,1]]
    assert all(str(c['sha'])==meta["input_sha256"] for c in chunks)
    assert int(chunks[1]['first'])==len(chunks[0]['D'])
    D,S=[np.concatenate([c[k] for c in chunks]) for k in ('D','sizes')]
    assert len(D)==len(docs)==len(S)
    sl=slice(j*len(qs)//n,(j+1)*len(qs)//n)
    Q,R=chunks[0]['Q'][sl],chunks[1]['R'][sl]
    qs=qs[sl]
    text=[q['question'] for q in qs]
    start=time.perf_counter()
    idx=Index(docs,D=D,sizes=S)
    t0=time.perf_counter()
    ranking=idx.search(text,Q,R,controls=True)
    t1=time.perf_counter()
    # Check the public search path on its own and compare to fine-grained batches.
    assert idx.search(text[:4],Q[:4],R[:4],batch=1)==ranking['primary'][:4]
    del idx
    now=time.perf_counter()
    prior=Prev(docs,D=D,sizes=S)
    t2=time.perf_counter()
    ranking['pair26']=prior.search(text,Q,R)
    times=[t0-start,t1-t0,t2-now,time.perf_counter()-t2]
    print('MIXTIMES',j,len(qs),times)
    # Alignment and labels are separate from retrieval.
    training=np.load("training31.npz")
    avoid=set(training["qid"])|set(training["qid2"])
    d=set(training["sup"])
    entries=[]
    for i,q in enumerate(qs):
        sup=[digest(" ".join(docs[j].casefold().split())) for g in q["support"] for j in g]
        h=digest(q["id"])
        ok=not(h in avoid or key(q["question"]) in avoid)
        atoms=['a'+digest(str(a)) for a in q.get("atoms",[])]
        entries.append((q['tag'],h," ".join(sup+atoms),q["hops"],bool(d.intersection(sup)),ok))
    y=[]
    for rows in ranking.values():
        hits=[]
        for q,row in zip(qs,rows):
            k,t=pack(row,S)
            v=retrieval(q,row,k)
            hits.append([v['complete'],v['recall'],v['complete5'],v['recall5'],t])
        y.append(hits)
    tag,qid,link,hops,seen,ok=zip(*entries)
    np.savez_compressed(f"new31_{j}.npz",tag=tag,qid=qid,link=link,hops=hops,seen=seen,
        ok=ok,methods=list(ranking),x=np.stack(y,axis=1),sha=meta['input_sha256'],
        docs=len(docs),times=times,ids=ranking["primary"])

def merge(n):
    rows=[dict(np.load(f"new31_{j}.npz")) for j in range(n)]
    assert len(set(str(row['sha']) for row in rows))==1
    assert all(np.array_equal(r['methods'],rows[0]['methods']) for r in rows)
    b={k:np.concatenate([a[k] for a in rows]) for k in ['tag','qid','link','hops','seen','ok','x','ids']}
    assert len(set(b['qid']))==len(b['x'])
    path=Path("mixed31.npz")
    np.savez_compressed(path,**b,methods=rows[0]['methods'],sha=rows[0]['sha'],docs=rows[0]['docs'],
        times=[r['times'] for r in rows])
    emit(path)
    stats(path)

def stats(path):
    from stats31 import bootstrap
    z=np.load(path);names=list(z['methods'])
    x=z['x'];primary=x[:,names.index('primary'),0]
    tags=['musique','2wikimultihopqa','hotpotqa']
    assert len(x)==len(set(z['qid']))
    ok=z['ok']
    diff=primary[:,None]-x[:,:,0]
    rng=np.random.default_rng(31181)
    tab={}
    print('MIXED',int(z['docs']),len(x),'excluded',int((~ok).sum()))
    # One component per connected subgraph, including cross-dataset overlaps.
    g=cluster(z["link"][ok])
    _,ix=np.unique(g,return_inverse=True)
    nc=len(np.bincount(ix))
    weights=[];delta=[]
    for tag in tags:
        sel=(z['tag']==tag)&ok
        assert sel.any()
        w=np.bincount(ix,weights=sel[ok].astype(float),minlength=nc)
        d=np.zeros((nc,len(names)))
        np.add.at(d,ix,diff[ok]*sel[ok,None])
        weights.append(w);delta.append(d)
    W=np.stack(weights,axis=1)
    D=np.concatenate(delta,axis=1)
    B=[]
    for _ in range(100):
        a=rng.integers(nc,size=(100,nc))+nc*np.arange(100)[:,None]
        cnt=np.bincount(a.ravel(),minlength=100*nc).reshape(100,nc).astype(float)
        assert np.min(cnt@W)>0
        B.append((cnt@D).reshape(100,3,-1)/(cnt@W)[:,:,None])
    B=np.concatenate(B,axis=0)
    means=[]
    for j,tag in enumerate(tags+['macro']):
        sel=(z['tag']==tag)&ok if j<3 else ok
        if j<3:
            means.append(x[sel].mean(0))
            samples=B[:,j,:]
            v=means[-1]
        else:
            samples=B.mean(1)
            v=np.mean(means,0)
        ci=np.quantile(samples,[.025,.975],axis=0)
        row=tab[tag]=dict(n=int(sel.sum()),seen=int(z['seen'][sel].sum()),
            hops={str(k):int(sum(z['hops'][sel]==k)) for k in np.unique(z['hops'][sel])},
            metrics=dict(zip(names,v.tolist())),delta=dict(zip(names,(v[names.index('primary'),0]-v[:,0]).tolist())),
            ci=dict(zip(names,ci.T.tolist())))
        print("FRESH31",tag,row["n"],row["seen"],row["hops"],
              dict(zip(names,np.round(v[:,0]*100,3).tolist())),row['delta']['pair26'],row['ci']['pair26'])
    tab.update(docs=int(z['docs']),sha=str(z['sha']),removed=int((~ok).sum()),groups=nc,
        largest=int(np.bincount(g).max()),columns=['complete','recall','complete5','recall5','tokens'])
    out=Path('mixed31.json')
    out.write_text(json.dumps(tab,separators=(',',':'))+'\n')
    emit(out)
if __name__=="__main__":
    if sys.argv[1]=="merge":merge(int(sys.argv[2]))
    else:run(int(sys.argv[1]),int(sys.argv[2]))
