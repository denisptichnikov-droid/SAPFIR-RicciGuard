"""Audit the reciprocal comparison with an independent lazy-TV implementation."""
import sys
import networkx as nx
import numpy as np
from hybrids.questions import quota,write,read
from transfer.stress import paired,c,load,ROOT,h,SEEDS,PRIMARY,EXTRA,weights,POOLS
from transfer.extract import masked


def tv4(g):
    nodes = sorted(g)
    a = nx.to_numpy_array(g,nodelist=nodes,weight=None)
    lazy = (np.eye(len(a))+a/a.sum(1,keepdims=True))/2
    p = np.linalg.matrix_power(lazy,4)
    ix = {n:i for i,n in enumerate(nodes)}
    def tv(x,y):
        return round(float(np.abs(p[ix[x]]-p[ix[y]]).sum())/2,12)
    return tv


def audit(panel):
    original = {(int(r["seed"]),r["method"]):(int(r["ok"]),int(r["bad"]))
                for r in read(ROOT/"stress"/(panel+".csv")) if r["scenario"]=="reciprocal"}
    f,q = load(panel)
    for seed in (h.SEEDS if panel in h.ALL else SEEDS):
        edits = paired(f,q,seed)
        obs = f+list(edits.values())
        g = c.graph(obs)
        ix = c.index(obs)
        tv = tv4(g)
        scores = []
        for u,r,s in edits:
            (v,a),(w,b) = c.paths(ix,(u,r,s))
            assert w==v
            y = 1 if q[u,r,s][1]==a else -1
            base = tv(u,v)
            d = round(round(base+tv(v,b),12)-round(base+tv(v,a),12),12)
            ka,kb = masked(g,v,a,b)
            scores.append([d*y,round(ka-kb,12)*y])
        values = np.array(scores)
        agree = (values!=0).all(axis=1)
        out = dict(panel=panel,seed=seed,common=int(agree.sum()))
        for j,m in enumerate(("sum_tv4","masked")):
            x = values[:,j]
            assert ((x>0).sum(),(x<0).sum())==original[seed,m],(panel,seed,m)
            out[m+"_common_ok"] = int((x[agree]>0).sum())
            out[m+"_ok6"],out[m+"_guessed"] = quota([(abs(v),(np.sign(v)+1)/2) for v in x])
        yield out


def summarize(rows):
    out = []
    rng = np.random.default_rng(5508)
    for name,pool in {**{p:(p,) for p in h.ALL+PRIMARY+EXTRA},**POOLS}.items():
        w = weights([dict(panel=p) for p in pool])
        cols = ("common","sum_tv4_common_ok","masked_common_ok","sum_tv4_ok6","masked_ok6",
                "sum_tv4_guessed","masked_guessed")
        avg = 0.
        samples = 0.
        for p,q in zip(pool,w,strict=True):
            x = np.array([[float(r[k]) for k in cols] for r in rows if r["panel"]==p])
            idx = rng.integers(len(x),size=(10000,len(x)))
            avg += q*x.mean(0)
            samples += q*x[idx].mean(1)
        valid = samples[:,0]>0
        dcommon = (samples[valid,2]-samples[valid,1])*100/samples[valid,0]
        dhalf = (samples[:,4]-samples[:,3])*100/6
        clo,chi = np.percentile(dcommon,[2.5,97.5]) if valid.all() else (None,None)
        hlo,hhi = np.percentile(dhalf,[2.5,97.5])
        v = (avg[0]/12,avg[1]/avg[0] if avg[0] else None,avg[2]/avg[0] if avg[0] else None,
             avg[3]/6,avg[4]/6,avg[5]/6,avg[6]/6)
        names = ("coverage","tv_accuracy","masked_accuracy","tv_half","masked_half",
                 "tv_half_guesses","masked_half_guesses")
        out.append(dict(group=name,**dict(zip(names,[round(100*z,7) if z is not None else "" for z in v],strict=True)),
                        common_lo=round(clo,7) if clo is not None else "",
                        common_hi=round(chi,7) if chi is not None else "",
                        half_lo=round(hlo,7),half_hi=round(hhi,7)))
    return out


if __name__=="__main__":
    path = ROOT/"common_runs.csv"
    if "--summary" not in sys.argv:
        write(path,[r for p in h.ALL+PRIMARY+EXTRA for r in audit(p)])
    write(ROOT/"common.csv",summarize(read(path)))
