"""Overlap test as fixed in PROTOCOL.md."""
import sys, json, time, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from cores import *
import multiprocessing as mp
def Fset(T,C):
    """T[x,y]=1 if x uses y. Sinks with in-cluster support."""
    S=T[np.ix_(C,C)]; f=np.zeros(len(C),bool); f[np.flatnonzero(C)[(S.sum(1)==0)&(S.sum(0)>0)]]=True; return f
def stat(F,K,C):
    o=e=0.
    for f,k,c in zip(F,K,C):
        if f.any() and k.sum()<c.sum(): o+=(f&k).sum(); e+=f.sum()*k.sum()/c.sum()
    return o,e
def nearest(row,C,size):
    """Membership weights of the `size` nearest vertices of C; ties shared equally."""
    w=np.zeros(len(row)); i=np.flatnonzero(C); v=np.round(row[i],9); s=np.sort(v)[size-1]
    w[i[v<s]]=1; t=i[v==s]; w[t]=(size-(v<s).sum())/len(t); return w
def evaluate(n,A,b,rng,full=True):
    T=np.zeros((n,n),np.int32); a=np.array(A); T[a[:,0],a[:,1]]=1
    deg=T.sum(0)+T.sum(1); K,C=b["K"],b["C"]; F=np.array([Fset(T,c) for c in C])
    o,e=stat(F,K,C); use=[j for j in range(len(K)) if F[j].any() and K[j].sum()<C[j].sum()]
    R=dict(clusters=len(K),used=len(use),lift=o/e,hit=o,expected=e,
      medK=float(np.median(K.sum(1))),medC=float(np.median(C.sum(1))),medF=float(np.median(F.sum(1))),
      recallF=o/sum(F[j].sum() for j in use),centre_in_F=float(np.mean([F[j,b["c"][j]] for j in use])),
      F_share=float(np.mean([F[j].sum()/C[j].sum() for j in use])),
      clusters_above=float(np.mean([(F[j]&K[j]).sum()>F[j].sum()*K[j].sum()/C[j].sum() for j in use])))
    if not full: return R
    bins=np.digitize(deg,[2,3,5,9,17])
    r1=np.zeros(1000); r2=np.zeros(1000)
    for j in use:
        c=np.flatnonzero(C[j]); f=F[j][c]; k=K[j][c]
        r1+=rng.hypergeometric(f.sum(),(~f).sum(),k.sum(),1000)
        for q in np.unique(bins[c]):
            z=bins[c]==q; kk=(k&z).sum()
            if kk: r2+=rng.hypergeometric((f&z).sum(),(~f&z).sum(),kk,1000)
    r3=[]; u,v=a.T
    for _ in range(200):
        p=rng.permutation(n); s=p[u]<p[v]; X=np.zeros((n,n),np.int32); X[np.where(s,u,v),np.where(s,v,u)]=1
        oo,ee=stat([Fset(X,c) for c in C],K,C); r3.append(oo/ee)
    r3=np.array(r3); pv=lambda r,x:(1+(r>=x).sum())/(1+len(r))
    R.update(p_random=pv(r1,o),lift_degree=o/r2.mean(),p_degree=pv(r2,o),lift_orient_null=r3.mean(),orient_q95=float(np.quantile(r3,.95)),p_orient=pv(r3,o/e))
    R["_F"]=F; R["_use"]=use; return R
def paired(F,use,b,dflow,dunit,rng):
    x=[]
    for j in use:
        s=int(b["K"][j].sum()); c=b["c"][j]; f=F[j]
        x.append([nearest(d[c],b["C"][j],s)[f].sum()/f.sum() for d in (dflow,dunit)])
    x=np.array(x); z=x[:,0]-x[:,1]; B=z[rng.integers(0,len(z),(5000,len(z)))].mean(1)
    return dict(flow=x[:,0].mean(),unit=x[:,1].mean(),diff=z.mean(),lo=np.quantile(B,.025),hi=np.quantile(B,.975))
def job(s):
    rng=np.random.default_rng(20261219); names,A,_=section(s); n=len(names)
    tgt=1+2*len({(min(e),max(e)) for e in A})/n; res={"section":s,"n":n,"arrows":len(A)}
    bs={st:build(n,A,st,tgt,10,.3,.2) for st in (0,2)}
    ev={st:evaluate(n,A,bs[st],rng) for st in bs}
    res["H4_flow_clusters"]=paired(ev[2]["_F"],ev[2]["_use"],bs[2],bs[2]["d"],bs[0]["d"],rng)
    res["H4_unit_clusters"]=paired(ev[0]["_F"],ev[0]["_use"],bs[0],bs[2]["d"],bs[0]["d"],rng)
    ex=[]
    for j in sorted(ev[2]["_use"],key=lambda j:-bs[2]["K"][j].sum())[:5]:
        f,k=ev[2]["_F"][j],bs[2]["K"][j]; ex.append(dict(centre=names[bs[2]["c"][j]],K=int(k.sum()),C=int(bs[2]["C"][j].sum()),F=int(f.sum()),both=[names[i] for i in np.flatnonzero(f&k)][:8],F_outside=[names[i] for i in np.flatnonzero(f&~k)][:8]))
    res["examples"]=ex
    for st in ev: res[f"steps{st}"]={k:v for k,v in ev[st].items() if k[0]!="_"}
    res["sens"]=[]
    for st,lam,th in [(10,.3,.2)]+[(st,l,t) for st in (0,2) for l,t in ((.1,.2),(1.,.2),(.3,.1),(.3,.5))]:
        e=evaluate(n,A,build(n,A,st,tgt,10,lam,th),rng); res["sens"].append(dict(steps=st,lam=lam,theta=th,**{k:e[k] for k in ("lift","p_random","lift_degree","p_degree","lift_orient_null","p_orient","used")}))
    return res
if __name__=="__main__":
    with mp.Pool(3) as p: out=p.map(job,SECTIONS,chunksize=1)
    json.dump(out,open(O/"overlap.json","w"),ensure_ascii=False,indent=1,default=float)
    print(json.dumps(out,ensure_ascii=False,indent=1,default=lambda x:round(float(x),4)))
