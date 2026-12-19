import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import time, sys
from common import *
import ricciguard as rg
from multiscale import multiscale
q, c = data()
X, _, _ = tfidf_matrix(c)
for k in (5, 10):
    g = knn_graph(X, k)
    print(f"k={k}: n={g.number_of_nodes()} m={g.number_of_edges()} comps={nx.number_connected_components(g)} "
          f"maxdeg={max(d for _,d in g.degree())}", flush=True)
    t=time.time(); p=rg.leiden(g,0); print(f"  leiden {time.time()-t:.2f}s groups={len(set(p.values()))}", flush=True)
    t=time.time(); out=rg.evolve(g,steps=10); print(f"  flow10 {time.time()-t:.1f}s", flush=True)
    t=time.time(); ms=multiscale(g); print(f"  multiscale(t=1..24) {time.time()-t:.1f}s", flush=True)
