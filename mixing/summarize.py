"""Paired estimates, matched time distributions and empirical scale diagnostics."""
import argparse
from io import StringIO
import csv

import numpy as np
from scipy.stats import spearmanr

from expansion import cases as c
from expansion.benchmark import write
from mixing.inputs import ALL, HERE, NEW, OLD
from mixing.queries import FIXED, METHODS, read, regress
from mixing.rules import RULES,TIMES

BOOT = 10_000
FIELDS = ("u1","u2","correct","wrong","coverage","post","second_u1",
          "second_tie","second_acc_at_half","guesses_at_half","u1_tol_1e8")
COLS = {m:j for j,m in enumerate(METHODS)}


def rnd(x):
    return round(float(x),6)


def weights():
    eye = np.eye(len(ALL))
    for p,w in zip(ALL,eye,strict=True):
        yield p,w
    yield "old5",(eye[:4].sum(0)+eye[4:7].mean(0))/5
    yield "new3",eye[len(OLD):].mean(0)


def data(rows,details,raw):
    shape = (len(ALL),len(c.SEEDS))
    scores = np.full((*shape,len(METHODS),len(FIELDS)),np.nan)
    profiles = np.empty(shape,dtype=object)
    off = {m:np.full(shape,np.nan) for m in RULES}
    for r in rows:
        i,j = ALL.index(r["panel"]),c.SEEDS.index(int(r["seed"]))
        k = COLS[r["method"]]
        a,b,d,e = (int(r[f]) for f in ("first_ok","first_bad","second_ok","second_bad"))
        good,bad = (a+d)/24,(b+e)/24
        post = (int(r["first_post"])+int(r["second_post"]))/(2*int(r["n"]))
        assert np.isnan(scores[i,j,k,0]) and a+b<=12 and d+e<=12
        scores[i,j,k] = (good-bad,good-2*bad,good,bad,good+bad,post,(d-e)/12,
                         1-(d+e)/12,float(r["ok6"])/6,int(r["guess6"])/6,int(r["stable"])/24)
    for r in details:
        if r["mode"]=="second":
            i,j = ALL.index(r["panel"]),c.SEEDS.index(int(r["seed"]))
            assert int(r["targets"])==12 and profiles[i,j] is None
            profiles[i,j]=r
            for m in RULES:
                assert np.allclose(scores[i,j,COLS[m]],scores[i,j,COLS["t"+r[m]]])
    for r in raw:
        i,j = ALL.index(r["panel"]),c.SEEDS.index(int(r["seed"]))
        t = int(r["t"])
        val = (int(r["correct"])-int(r["wrong"]))/24 + scores[i,j,COLS["subjects"],0]
        if t in TIMES:
            assert abs(val-scores[i,j,COLS[f"t{t}"],0])<1e-10
        assert np.isnan(off[r["method"]][i,j])
        off[r["method"]][i,j]=100*val
    assert np.isfinite(scores).all() and all(np.isfinite(v).all() for v in off.values())
    assert all(r is not None for r in profiles.ravel())
    return scores*100,profiles,off


def summary(scores):
    for name,w in weights():
        means = np.einsum("p,psmk->mk",w,scores)/len(c.SEEDS)
        for method,vals in zip(METHODS,means,strict=True):
            fields = dict(zip(FIELDS,map(rnd,vals),strict=True))
            acc = 100*vals[2]/vals[4] if vals[4] else ""
            yield dict(group=name,method=method,**fields,issued_acc=rnd(acc) if acc!="" else "")


def panel_report(scores,profiles,off):
    for i,p in enumerate(ALL):
        def median(k):
            return float(np.median([float(x[k]) for x in profiles[i]]))
        avg = scores[i].mean(0)[:,0]
        fixed = avg[[COLS[m] for m in FIXED]]
        best = [t for t,x in zip(TIMES,fixed,strict=True) if x>=max(fixed)-1e-8]
        row = dict(panel=p,rel=rnd(median("t_rel")),mix=rnd(median("t_mix")),
                   c_mix=rnd(median("c_mix")),c_contrast=rnd(median("c_contrast")),
                   best_times=" ".join(map(str,best)),best_u1=rnd(max(fixed)),
                   early_c=rnd(min(best)/median("t_rel")),late_c=rnd(max(best)/median("t_rel")))
        for m in RULES:
            row[m+"_times"]=" ".join(str(x[m]) for x in profiles[i])
            row[m+"_u1"]=rnd(avg[COLS[m]])
            row[m+"_offgrid"]=rnd(off[m][i].mean())
        yield row


def correlations(panels):
    for name,group in [("all10",ALL),("old7",OLD),("new3",NEW)]:
        data = [r for r in panels if r["panel"] in group]
        for x in ("mix","rel"):
            for label,f in [("earliest",min),("latest",max)]:
                t = [f(map(int,r["best_times"].split())) for r in data]
                rho = spearmanr([row[x] for row in data],t).statistic
                yield dict(group=name,n=len(group),clock=x,tie_rule=label,spearman=rnd(rho))


def contrasts(scores,profiles,off):
    """Within-panel bootstrap. Independent reassignment integrates out all times."""
    n = len(c.SEEDS)
    w = np.random.default_rng(20261218).multinomial(n,[1/n]*n,size=(len(ALL),BOOT))/n
    fixed = scores[:,:,[COLS[m] for m in FIXED],0]

    for name,wt in weights():
        if name in ALL:
            continue
        def aggregate(x):
            return np.einsum("p,ps->",wt,x)/n, np.einsum("p,pbs,ps->b",wt,w,x)

        def difference(method,ref,x,y):
            mu,boot = x[0]-y[0],x[1]-y[1]
            lo,hi = np.percentile(boot,[2.5,97.5])
            return dict(group=name,method=method,reference=ref,u1=rnd(x[0]),ref_u1=rnd(y[0]),
                        delta=rnd(mu),lo=rnd(lo),hi=rnd(hi))

        methods = {m:aggregate(scores[:,:,k,0]) for m,k in COLS.items()}
        for m in (*RULES,"mix_quarter","mix_half","mix_double","mix_quad","t4","t96","t16"):
            for b in ("t96","t16","t4","legacy","tv_mix","subjects"):
                if m!=b:
                    yield difference(m,b,methods[m],methods[b])
        for m,b in [("contrast","tv_contrast"), *((f"t{t}",f"tv{t}") for t in TIMES)]:
            yield difference(m,b,methods[m],methods[b])
        expectation = np.einsum("p,pst->t",wt,fixed)/n
        boot_fixed = np.einsum("p,pbt->bt",wt,w@fixed)
        for m in (*RULES,"tv_contrast","tv_mix"):
            # Remove the association between each target graph and the assigned t,
            # preserving the weighted marginal distribution in each bootstrap draw.
            chosen = np.array([[int(r[m.removeprefix("tv_")]) for r in v] for v in profiles])
            hist = (chosen[:,:,None]==np.array(TIMES)).astype(float)
            counts = np.einsum("p,pst->t",wt,hist)/n
            boot_counts = np.einsum("p,pbt->bt",wt,w@hist)
            if m.startswith("tv_"):
                base = scores[:,:,[COLS[f"tv{t}"] for t in TIMES],0]
                dist = np.einsum("p,pst->t",wt,base)/n
                draws = np.einsum("p,pbt->bt",wt,w@base)
                null = (counts@dist,(boot_counts*draws).sum(1))
            else:
                null = (counts@expectation,(boot_counts*boot_fixed).sum(1))
            yield difference(m,"independent_time",methods[m],null)
            if m.startswith("tv_"):
                for b in ("tv4","tv8","t96","t16"):
                    yield difference(m,b,methods[m],methods[b])
                continue
            exact = aggregate(off[m])
            for b in (m,"t96","t16"):
                yield difference(m+"_offgrid",b,exact,methods[b])


def generate():
    runs = read(HERE/"runs.csv")
    regress(runs)
    inputs = data(runs,read(HERE/"components.csv"),read(HERE/"offgrid.csv"))
    panels = list(panel_report(*inputs))
    return {"summary":list(summary(inputs[0])), "panels":panels,
            "correlations":list(correlations(panels)), "contrasts":list(contrasts(*inputs))}


def check():
    for name,table in generate().items():
        stream = StringIO()
        out = csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(table)
        assert stream.getvalue()==(HERE/(name+".csv")).read_text(encoding="utf-8"),name


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    if not parser.parse_args().check:
        for name,table in generate().items():
            write(HERE/(name+".csv"),table)
    check()
    print("Paired summaries and previous baselines verified")
