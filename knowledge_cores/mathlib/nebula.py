"""Tests A and B of PROTOCOL2.md."""
import sys, pathlib, json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from overlap import *
NEW=["Mathlib."+s for s in ("NumberTheory.NumberField","Algebra.Lie","Probability.Kernel","Analysis.Convex","Topology.UniformSpace")]
def adj(n,A):
    T=np.zeros((n,n),np.int32); a=np.array(A); T[a[:,0],a[:,1]]=1; return T
def testA(n,A,st,rng):
    T=adj(n,A); deg=T.sum(0)+T.sum(1); tgt=1+2*len({(min(e),max(e)) for e in A})/n
    b=build(n,A,st,tgt,10,.3,.2); K,C,c=b["K"],b["C"],b["c"]; F=np.array([Fset(T,x) for x in C])
    J=[j for j in range(len(c)) if F[j].any() and K[j].sum()<C[j].sum()]
    near=[]
    for j in J:
        o=[x for x in np.flatnonzero(C[j]) if x!=c[j]]; o.sort(key=lambda x:(abs(int(deg[x])-int(deg[c[j]])),x)); near.append(F[j][o[:5]].mean())
    me=np.array([F[j,c[j]] for j in J],float); d=me-near; B=d[rng.integers(0,len(d),(5000,len(d)))].mean(1)
    G=(T.sum(1)==0)&(T.sum(0)>0); u=sorted(set(c)); top=lambda v:sorted(range(n),key=lambda x:(-v[x],x))[:len(u)]
    return dict(steps=st,N=len(u),lift=(lambda q:q[0]/q[1])(stat(F,K,C)),centre=me.mean(),similar=np.mean(near),lo=np.quantile(B,.025),hi=np.quantile(B,.975),
      glob_base=G.mean(),glob_centres=G[u].mean(),glob_top_degree=G[top(deg)].mean(),glob_top_used=G[top(T.sum(0))].mean())
def green(n,L,lam):
    W=np.zeros((n,n))
    for (u,v),l in L.items(): W[u,v]=W[v,u]=np.exp(-l*l)
    return np.linalg.inv(np.diag(W.sum(1)+lam)-W)
def cloud(G,S): return G[:,S]@np.linalg.solve(G[np.ix_(S,S)],np.ones(len(S)))
def testB(n,A,rng):
    hid=set(rng.choice(len(A),len(A)//10,replace=False).tolist()); tr=[e for i,e in enumerate(A) if i not in hid]; te=[A[i] for i in sorted(hid)]
    und=sorted({(min(e),max(e)) for e in tr}); g=nx.Graph(); g.add_nodes_from(range(n)); g.add_edges_from(und)
    U={e:1. for e in und}; L={(int(a),int(b)):float(l) for (a,b),l in rg.evolve(g,2)[1].items()}
    T=adj(n,tr); Y=((T+T.T)>0).astype(float); deg=Y.sum(0); use=T.sum(0)
    GG={("unit",.3):green(n,U,.3),("flow",.3):green(n,L,.3),("unit",.03):green(n,U,.03),("flow",.03):green(n,L,.03)}
    AA=Y@np.diag(1/np.log(np.maximum(deg,2)))@Y
    R={}; xs=[]
    for x,y in te:
        if deg[x]==0: continue
        S=[x]+np.flatnonzero(T[x]).tolist(); s={"popularity":use.astype(float),"adamic":AA[x]}
        for (k,l),M in GG.items(): s[f"{k}_{l}"]=np.round(cloud(M,S),12)
        s["unit_x_pop"]=s["unit_0.3"]*np.log1p(use); s["flow_x_pop"]=s["flow_0.3"]*np.log1p(use)
        ok=np.ones(n,bool); ok[S]=False
        for k,v in s.items(): R.setdefault(k,[]).append(1+(v[ok]>v[y]).sum()+((v[ok]==v[y]).sum()-1)/2)
        xs.append(x)
    R={k:np.array(v,float) for k,v in R.items()}; ux,inv=np.unique(xs,return_inverse=True); cnt=np.bincount(inv)
    idx=rng.integers(0,len(ux),(3000,len(ux)))
    def ci(a,b):
        s=np.bincount(inv,1/R[a]-1/R[b]); z=s[idx].sum(1)/cnt[idx].sum(1); return [s.sum()/cnt.sum(),np.quantile(z,.025),np.quantile(z,.975)]
    return dict(tests=len(xs),mrr={k:(1/v).mean() for k,v in R.items()},hit10={k:(v<=10).mean() for k,v in R.items()},median={k:np.median(v) for k,v in R.items()},
      unit_vs_pop=ci("unit_0.3","popularity"),unit_vs_adamic=ci("unit_0.3","adamic"),flow_vs_unit=ci("flow_0.3","unit_0.3"),flowpop_vs_unitpop=ci("flow_x_pop","unit_x_pop"),unitpop_vs_pop=ci("unit_x_pop","popularity"),unitpop_vs_adamic=ci("unit_x_pop","adamic"))
def job(s):
    rng=np.random.default_rng(20261219); _,A,cyc=section(s); n=len(_)
    return dict(section=s,n=n,arrows=len(A),B=testB(n,A,rng),A=[testA(n,A,st,rng) for st in (2,0)])
if __name__=="__main__":
    with mp.Pool(3) as p:
        out=[]
        for r in p.imap(job,NEW):
            out.append(r); print(json.dumps(r,default=lambda x:round(float(x),4)),flush=True)
    json.dump(out,open(O/"nebula.json","w"),indent=1,default=float)
