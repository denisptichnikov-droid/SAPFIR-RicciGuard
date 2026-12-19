"""H1 of the Vietoris-Rips complex (mod 2) for a 6-cycle with and without a hub."""
import itertools, numpy as np, networkx as nx
def rank2(M):
    M=M.copy()%2; r=0
    for c in range(M.shape[1]):
        p=next((i for i in range(r,M.shape[0]) if M[i,c]),None)
        if p is None: continue
        M[[r,p]]=M[[p,r]]
        for i in range(M.shape[0]):
            if i!=r and M[i,c]: M[i]^=M[r]
        r+=1
        if r==M.shape[0]: break
    return r
def betti(G,r):
    d=dict(nx.all_pairs_shortest_path_length(G)); V=sorted(G); ok=lambda s:all(d[a][b]<=r for a,b in itertools.combinations(s,2))
    E=[s for s in itertools.combinations(V,2) if ok(s)]; T=[s for s in itertools.combinations(V,3) if ok(s)]
    d1=np.array([[int(v in e) for e in E] for v in V]); d2=np.array([[int(set(e)<=set(t)) for t in T] for e in E]) if T else np.zeros((len(E),1),int)
    return len(V)-rank2(d1), len(E)-rank2(d1)-rank2(d2)
C=nx.cycle_graph(6); W=nx.wheel_graph(7)
for r in (1,2,3): print("r",r,"without hub (b0,b1)",betti(C,r),"with hub",betti(W,r))
