"""Chunks of several Mathlib areas for the clustering test. Explicit arrows x->y (x uses y) inside the chunk, cycles glued, largest weak component."""
import pickle, pathlib, networkx as nx, numpy as np
H=pathlib.Path(__file__).resolve().parent; D=H/"data"
CHUNKS={"A":["SetTheory","Probability","Computability","FieldTheory"],
        "B":["NumberTheory","Geometry","Logic"],
        "C":["GroupTheory","AlgebraicTopology","ModelTheory","RepresentationTheory"]}
def chunk(name):
    meta,E=pickle.load(open(D/"explicit.pkl","rb")); areas=set(CHUNKS[name])
    def mod(n):
        p=(meta[n][0] or "").split(".")
        return p if p[0]=="Mathlib" and len(p)>=3 and p[1] in areas else None
    g=nx.DiGraph(sorted((a,b) for a,b in E if a!=b and mod(a) and mod(b)))
    g=g.subgraph(sorted(max(nx.weakly_connected_components(g),key=len)))
    scc=[sorted(c) for c in nx.strongly_connected_components(g)]; scc.sort()
    of={x:i for i,c in enumerate(scc) for x in c}
    A=sorted({(of[a],of[b]) for a,b in g.edges if of[a]!=of[b]})
    names=[c[0] for c in scc]
    # reference labels: module path levels 1..3 (area, area.sub, area.sub.subsub); shorter paths padded with themselves
    lab=[]
    for n in names:
        p=mod(n)[1:]; lab.append(tuple(".".join(p[:k]) for k in (1,2,3)))
    return names,A,lab
if __name__=="__main__":
    for c in CHUNKS:
        names,A,lab=chunk(c); n=len(names)
        und=sorted({(min(e),max(e)) for e in A}); u=np.array(und)
        deg=np.bincount(u.ravel(),minlength=n)
        print(c,"n",n,"arrows",len(A),"und",len(und),"maxdeg",deg.max(),"sum deg*deg",int((deg[u[:,0]]*deg[u[:,1]]).sum()),
              "classes",[len(set(l[k] for l in lab)) for k in range(3)])
