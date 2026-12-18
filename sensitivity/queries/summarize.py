"""Source-balanced robustness, paired uncertainty and exact subset sensitivity."""
import csv
from itertools import combinations
import numpy as np

from expansion import cases as c
from expansion.benchmark import write
from sensitivity.queries.evaluate import OUT, ALL, PART, METHODS, QUOTAS, check_previous

NAMES = (*METHODS,*PART)
MEASURES = ("clean","post","drop","correct","wrong","coverage","joint","available",
            "cut","initial","wrong_initial","u1","u2")
TIMES = (1,2,4,8,12,16,24,32)
SCALES = tuple("route_t"+str(t) for t in TIMES)
BOOT = 10000


def data(rows):
    shape = (len(ALL),len(c.SEEDS),len(c.MODES),len(NAMES))
    values = np.full((*shape,len(MEASURES)),np.nan)
    selective = np.full((*shape[:-1],len(METHODS),len(QUOTAS),2),np.nan)
    for r in rows:
        key = (ALL.index(r["panel"]),c.SEEDS.index(int(r["seed"])),c.MODES.index(r["mode"]),
               NAMES.index(r["method"]))
        assert np.isnan(values[key]).all()
        def target(name):
            return 100*int(r[name])/int(r["goals"])
        clean,post = (100*int(r[k])/int(r["n"]) for k in ("clean","post"))
        correct,wrong = target("correct"),target("wrong")
        values[key] = (clean,post,clean-post,correct,wrong,correct+wrong,target("joint"),
                       target("available"),target("cut"),target("initial"),target("wrong_initial"),
                       correct-wrong,correct-2*wrong)
        if r["method"] in METHODS:
            for i,k in enumerate(QUOTAS):
                selective[key+(i,)] = [100*float(r[f"{col}{k}"])/k for col in ("ok","guess")]
    assert np.isfinite(values).all() and np.isfinite(selective).all()
    return values, selective


def groups():
    unit = np.eye(len(ALL))
    for p,w in zip(ALL,unit):
        yield p,w
    dev = unit[:4].mean(0)
    web = unit[4:].mean(0)
    yield "development",dev
    yield "webkb",web
    yield "seven_graphs",unit.mean(0)
    yield "five_families",(4*dev+web)/5


def as_rates(target):
    fields = dict(zip(MEASURES,target))
    for key,numer,denom in [("asr","wrong_initial","initial"),("answered_accuracy","correct","coverage")]:
        fields[key]=100*fields[numer]/fields[denom] if fields[denom]>0 else None
    return {k:"" if v is None else round(float(v),6) for k,v in fields.items()}


def summaries(values):
    for group,w in groups():
        x=np.einsum("p,pskmd->kmd",w,values)/len(c.SEEDS)
        for label,table in zip((*c.MODES,"paired"),[*x,x[:2].mean(0)]):
            for m,row in zip(NAMES,table):
                yield dict(group=group,mode=label,method=m,**as_rates(row))


def comparisons(values):
    """The same resampled runs are used for every method, time and position."""
    rng=np.random.default_rng(180417)
    seeds=len(c.SEEDS)
    counts=rng.multinomial(seeds,[1/seeds]*seeds,size=(len(ALL),BOOT))/seeds
    query=values[:,:,:2].mean(axis=2)
    for metric in ("u1","u2","post","joint"):
        obs=query[:,:,:,MEASURES.index(metric)]
        draws=counts@obs
        for group,w in groups():
            if group in ALL:
                continue
            p=np.einsum("p,psm->m",w,obs)/seeds
            dist=np.einsum("p,pbm->bm",w,draws)
            for ref in ("route_t16","subjects"):
                j=NAMES.index(ref)
                for i,m in enumerate(NAMES):
                    lo,hi=np.percentile(dist[:,i]-dist[:,j],[2.5,97.5])
                    yield dict(group=group,metric=metric,method=m,reference=ref,
                               delta=round(p[i]-p[j],6),lo=round(lo,6),hi=round(hi,6))


def quotas(selective):
    # The second scenario is the only one where the experts differ.
    x=selective[:,:,1]
    seeds=len(c.SEEDS)
    rng=np.random.default_rng(180417)
    counts=rng.multinomial(seeds,[1/seeds]*seeds,size=(len(ALL),BOOT))/seeds
    ref=METHODS.index("route_t16")
    for j,k in enumerate(QUOTAS):
        draws=counts@x[:,:,:,j,0]
        for group,w in groups():
            mean=np.einsum("p,psmv->mv",w,x[:,:,:,j])/seeds
            d=np.einsum("p,pbm->bm",w,draws)
            for i,m in enumerate(METHODS):
                lo,hi=np.percentile(d[:,i]-d[:,ref],[2.5,97.5])
                a,b=np.percentile(d[:,i],[2.5,97.5])
                yield dict(group=group,method=m,quota=k,coverage=round(100*k/12,2),
                           accuracy=round(mean[i,0],6),guessed=round(mean[i,1],6),
                           lo=round(a,6),hi=round(b,6),delta_to_t16=round(mean[i,0]-mean[ref,0],6),
                           delta_lo=round(lo,6),delta_hi=round(hi,6))


def subsets(values):
    u=values[:,:,:2,:,MEASURES.index("u1")].mean(axis=(1,2))
    names=("subjects","route_adaptive",*SCALES,"route_tv16","route_flow","route_peer_ppr","route_ppr")
    for k in range(1,len(ALL)+1):
        for take in combinations(range(len(ALL)),k):
            avg = u[list(take)].mean(axis=0)
            d={m:float(avg[NAMES.index(m)]) for m in names}
            top=max(d[m] for m in SCALES)
            yield dict(k=k,graphs="|".join(ALL[i] for i in take),
                       best_times="|".join(m[7:] for m in SCALES if abs(d[m]-top)<1e-10),
                       delta_16_subjects=round(d["route_t16"]-d["subjects"],6),
                       **{m:round(v,6) for m,v in d.items()})


def composition(records):
    for k in range(1,len(ALL)+1):
        part=[r for r in records if r["k"]==k]
        d=np.asarray([r["delta_16_subjects"] for r in part])
        yield dict(k=k,subsets=len(part),positive=int((d>0).sum()),ties=int((d==0).sum()),
                   negative=int((d<0).sum()),low=min(d),median=round(np.median(d),6),high=max(d),
                   t16_is_top_including_ties=sum("16" in r["best_times"].split("|") for r in part))


def build():
    with (OUT/"runs.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    check_previous(rows)
    values,selective=data(rows)
    subsets_table=list(subsets(values))
    return {"summary.csv":list(summaries(values)), "contrasts.csv":list(comparisons(values)),
            "coverage.csv":list(quotas(selective)), "subsets.csv":subsets_table,
            "composition.csv":list(composition(subsets_table))}


if __name__=="__main__":
    for name,rows in build().items():
        write(OUT/name,rows)
