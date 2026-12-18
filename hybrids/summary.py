"""Source-balanced estimates from paired counts. Rebuild without raw graphs."""
from io import StringIO
import csv
import sys
import numpy as np

from expansion import cases as c
from hybrids.questions import METHODS,read,write
from hybrids.panels import HERE,OLD,ALL,SEEDS,load

METRICS = ("u1","u2","correct","wrong","coverage","post","second_u1",
           "second_half","quota_guesses","stable_u1","swap_u1","swap_coverage")
N_BOOT = 10000


def family(p):
    return "WebKB" if p in c.WEBKB else p


def groups(panels,results):
    for p,w in zip(panels,np.eye(len(panels)),strict=True):
        yield p,w
    for name,pool in results.items():
        labels = [family(p) for p in pool]
        w = np.array([1/labels.count(family(p)) if p in pool else 0 for p in panels])
        yield name,w/w.sum()


def vector(row):
    a,b,c1,d = [int(row[x]) for x in ("first_ok","first_bad","second_ok","second_bad")]
    good,bad = (a+c1)/24,(b+d)/24
    u,v = int(row["swap_ok"]),int(row["swap_bad"])
    assert u==v and u+v<=12 and 0<=a+b<=12 and 0<=c1+d<=12
    post = (int(row["first_post"])+int(row["second_post"]))/(2*int(row["n"]))
    assert 0<=post<=1 and 0<=float(row["ok6"])<=6
    return (good-bad,good-2*bad,good,bad,good+bad,post,(c1-d)/12,
            float(row["ok6"])/6,int(row["guess6"])/6,int(row["stable"])/24,
            (u-v)/12,(u+v)/12)


def tensor(rows):
    a = np.full((len(ALL),len(SEEDS),len(METHODS),len(METRICS)),np.nan)
    for row in rows:
        k = ALL.index(row["panel"]),SEEDS.index(int(row["seed"])),METHODS.index(row["method"])
        assert np.isnan(a[k][0])
        a[k] = vector(row)
    assert np.isfinite(a).all()
    return a*100


def num(x):
    return round(float(x),6)


def estimates(a,panels,methods,fields,pools):
    table = []
    for name,w in groups(panels,pools):
        mean = np.einsum("p,psmk->mk",w,a)/a.shape[1]
        for m,row in zip(methods,mean,strict=True):
            f = dict(zip(fields,map(num,row),strict=True))
            acc = 100*row[fields.index("correct")]/row[fields.index("coverage")] if f["coverage"] else 0
            table.append(dict(group=name,method=m,**f,issued_acc=num(acc) if f["coverage"] else ""))
    return table


def intervals(a,panels,methods,fields,pools,refs,metrics,primary):
    """Pointwise percentiles plus max-deviation band per reference and metric."""
    n = a.shape[1]
    rng = np.random.default_rng(907123)
    boot = rng.multinomial(n,[1/n]*n,size=(len(panels),N_BOOT))/n
    table = []
    for name,w in groups(panels,pools):
        if name not in pools:
            continue
        labels = [family(p) for p in panels]
        fam = sorted(set(family(p) for p in pools[name]))
        for metric in metrics:
            x = a[:,:,:,fields.index(metric)]
            mu = np.einsum("p,psm->m",w,x)/n
            draw = np.einsum("p,pbm->bm",w,boot@x)
            family_means = np.array([x[np.array(labels)==f].mean(axis=(0,1)) for f in fam])
            for ref in refs:
                j = methods.index(ref)
                delta = mu-mu[j]
                bootdiff = draw-draw[:,j,None]
                rad = np.percentile(abs(bootdiff-delta).max(axis=1),95)
                lo,hi = np.percentile(bootdiff,[2.5,97.5],axis=0)
                changes = family_means-family_means[:,j,None]
                omit = (changes.sum(0)-changes)/(len(fam)-1)
                for k,method in enumerate(methods):
                    if method==ref or (ref!=primary and method not in refs and metric!="u1"):
                        continue
                    table.append(dict(group=name,metric=metric,method=method,ref=ref,
                        delta=num(delta[k]),lo=num(lo[k]),hi=num(hi[k]),
                        band_lo=num(delta[k]-rad),band_hi=num(delta[k]+rad),
                        wins=int((changes[:,k]>1e-8).sum()),losses=int((changes[:,k]<-1e-8).sum()),
                        families=len(fam),omit_min=num(omit[:,k].min()),omit_max=num(omit[:,k].max())))
    return table


def output(name,rows,check):
    path = HERE/(name+".csv")
    if not check:
        write(path,rows)
    s = StringIO()
    w = csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    assert path.read_text(encoding="utf-8")==s.getvalue(),name


def run(check=True):
    rows = read(HERE/"runs.csv")
    a = tensor(rows)
    pools = {"prior8":OLD,"new5":ALL[len(OLD):],"all13":ALL}
    output("summary",estimates(a,ALL,METHODS,METRICS,pools),check)
    refs = ("geo4","w4","tv4","w_contrast","w16","sum_tv4","multi")
    contrasts = intervals(a,ALL,METHODS,METRICS,pools,refs,("u1","second_half","u2"),"geo4")
    output("contrasts",contrasts,check)
    return len(rows)


if __name__=="__main__":
    print(run("--check" in sys.argv),"paired rows verified")
