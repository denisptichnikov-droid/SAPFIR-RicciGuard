"""Cache curvature and evolved lengths. No labels or question keys used."""
import hashlib
import json
from pathlib import Path
import sys
import time
from external import graph, rg, VERSION
from hybrid4_data import SEEDS, dataset, instance

CACHE = Path(__file__).resolve().parent / "build" / "hybrid4"


def geometry(g):
    edges = sorted(g.edges)
    raw = json.dumps([VERSION,sorted(g),edges,"steps=10"])
    path = CACHE / (hashlib.sha256(raw.encode()).hexdigest()+".json")
    if path.exists():
        a,b = json.loads(path.read_text())
        assert len(a)==len(b)==len(edges) and min(b)>0
        return dict(zip(edges,a)),dict(zip(edges,b))
    k,dist,_,_ = rg.evolve(g,steps=10)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps([[scores[e] for e in edges] for scores in [k,dist]]))
    return k,dist


if __name__=="__main__":
    for d in sys.argv[1:]:
        data = dataset(d)
        t = time.perf_counter()
        for seed in SEEDS:
            clean,_,_,_,extra = instance(data,seed)
            for edit in [[],extra["cycle"],extra["random"]]:
                geometry(graph(clean+edit))
            print(d,seed,round(time.perf_counter()-t,1),flush=True)
