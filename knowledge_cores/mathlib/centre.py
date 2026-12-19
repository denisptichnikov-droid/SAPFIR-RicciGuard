"""EXPLORATORY, written after seeing overlap.json: is the CENTRE of K_j a foundation (in F_j)?
Also checks the structural reason for the negative overlap: no arrows inside F_j."""
import sys, pathlib, json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from overlap import *
out=[]
for s in SECTIONS:
    names,A,_=section(s); n=len(names); T=np.zeros((n,n),np.int32); a=np.array(A); T[a[:,0],a[:,1]]=1
    deg=T.sum(0)+T.sum(1); tgt=1+2*len({(min(e),max(e)) for e in A})/n; u,v=a.T
    for st in (0,2,10):
        rng=np.random.default_rng(7); b=build(n,A,st,tgt,10,.3,.2); K,C,c=b["K"],b["C"],np.array(b["c"])
        F=np.array([Fset(T,x) for x in C]); J=[j for j in range(len(c)) if F[j].any() and K[j].sum()<C[j].sum()]
        obs=np.mean([F[j,c[j]] for j in J]); base=np.mean([F[j].sum()/C[j].sum() for j in J])
        # nearest degree: 5 other cluster vertices with the closest degree
        near=[]; 
        for j in J:
            o=[x for x in np.flatnonzero(C[j]) if x!=c[j]]; o.sort(key=lambda x:(abs(int(deg[x])-int(deg[c[j]])),x)); near.append(F[j][o[:5]].mean())
        ori=[]
        for _ in range(200):
            p=rng.permutation(n); z=p[u]<p[v]; X=np.zeros((n,n),np.int32); X[np.where(z,u,v),np.where(z,v,u)]=1
            ori.append(np.mean([Fset(X,C[j])[c[j]] for j in J]))
        top=np.mean([F[j][max(np.flatnonzero(C[j]),key=lambda x:(deg[x],-x))] for j in J])
        used=np.mean([F[j][max(np.flatnonzero(C[j]),key=lambda x:(T[np.ix_(C[j],[x])].sum(),-x))] for j in J])
        d=np.array([F[j,c[j]] for j in J])-np.array(near); B=d[rng.integers(0,len(d),(5000,len(d)))].mean(1)
        inner=sum(T[np.ix_(f,f)].sum() for f in F)
        one=np.mean([(F[j]&K[j]).sum()<=1 for j in J])
        r=dict(section=s,steps=st,cores=len(J),distinct_centres=len(set(c)),centre_in_F=obs,random_vertex=base,similar_degree=np.mean(near),diff_lo=np.quantile(B,.025),diff_hi=np.quantile(B,.975),orient_mean=np.mean(ori),orient_max=max(ori),max_degree_vertex=top,most_used_vertex=used,arrows_inside_F=int(inner),share_K_with_at_most_one_F=one,lift=(lambda q:q[0]/q[1])(stat(F,K,C)))
        out.append(r); print({k:(x if isinstance(x,(str,int)) else round(float(x),3)) for k,x in r.items()},flush=True)
json.dump(out,open(O/"centre.json","w"),indent=1,default=float)
