"""Evaluate the frozen models, including nested out-of-family predictions."""
from collections import Counter
import json
import numpy as np
from hybrids.questions import quota,write,read
from hybrids.summary import family
from transfer.extract import ROOT, PRIMARY, FRESH, BASE, h, dataset
from transfer.fit import matrix,weights

EXTRA = tuple(p for p in FRESH if p not in PRIMARY)
POOLS = {"old_cv":h.OLD,"seen5":h.NEW,"primary":PRIMARY,
         "additional":EXTRA,"fresh4":PRIMARY+EXTRA}
ALIAS = dict(w_contrast_max="w_contrast",geo4_max="geo4",degree_cost="degree",masked_cost="masked")
METRICS = ("u1","u2","coverage","first_u1","second_u1","second_u2","second_ok","second_bad",
           "second_coverage","second_half","quota_guesses","second_no_leaf","leaf_pct")
REFS = ("sum_tv4","w_contrast","sum_w4","geo4","degree","masked","no_w","augmented")
NBOOT = 10000


def margins(rows,params):
    panel = rows[0]["panel"]
    assert {r["panel"] for r in rows}=={panel}
    fold = family(panel) if panel in h.OLD else "full"
    for m in BASE:
        yield ALIAS.get(m,m),matrix(rows,[m]).ravel()
    for name,obj in params["models"].items():
        x = matrix(rows,obj["features"])
        b = np.array(obj["fits"][fold]["coefficients"])
        score = x@b
        yield name,np.where(np.abs(score)<=1e-10,0.,np.round(score,12))


def runs(panel,params):
    rows = dataset([panel])
    first = matrix(rows,["first"]).reshape(-1,12)
    target = matrix(rows,["target"]).reshape(-1,12)
    leaf = matrix(rows,["leaf"]).reshape(-1,12)
    assert np.isin(target,[-1,1]).all() and np.isin(first,[-1,0,1]).all()
    for m,x in margins(rows,params):
        for i,scores in enumerate(x.reshape(-1,12)):
            y = np.sign(scores)*target[i]
            a,b = (first[i]>0).mean(),(first[i]<0).mean()
            c,d = (y>0).mean(),(y<0).mean()
            ok6,guessed = quota([(abs(s),(t+1)/2) for s,t in zip(scores,y,strict=True)])
            record = [(a-b+c-d)/2,(a+c-2*(b+d))/2,(a+b+c+d)/2,a-b,c-d,c-2*d,c,d,c+d,
                      ok6/6,guessed/6,(y*(1-leaf[i])).mean(),leaf[i].mean()]
            yield dict(panel=panel,seed=int(rows[12*i]["seed"]),method=m,
                       **dict(zip(METRICS,record,strict=True)))


def previous_check(records):
    oldpath = h.HERE/"runs.csv"
    if not oldpath.is_file():
        return 0
    prev = {(r["panel"],int(r["seed"]),r["method"]):r for r in read(oldpath)}
    verified = 0
    for r in records:
        key = (r["panel"],r["seed"],r["method"])
        if key[0] not in h.ALL or key[2] not in REFS[:4]:
            continue
        row = prev[key]
        for m,k in (("second_ok","second_ok"),("second_bad","second_bad"),("second_half","ok6")):
            assert abs(float(row[k])-r[m]*(6 if k=="ok6" else 12))<1e-8, (key,m,row[k],r[m])
        assert abs(12*r["first_u1"]-(int(row["first_ok"])-int(row["first_bad"])))<1e-8
        verified += 1
    assert verified==480
    return verified


def tables(records):
    panels = h.ALL+PRIMARY+EXTRA
    methods = tuple(dict.fromkeys(r["method"] for r in records))
    values = {}
    for p in panels:
        values[p] = np.array([[[r[k] for k in METRICS] for r in records
                              if r["panel"]==p and r["method"]==m] for m in methods]).transpose(1,0,2)*100
    rng = np.random.default_rng(20261218)
    boots = {p:rng.multinomial(len(x),[1/len(x)]*len(x),size=NBOOT)/len(x) for p,x in values.items()}
    est,ci = [],[]
    for name,group in {**{p:(p,) for p in panels},**POOLS}.items():
        w = weights([dict(panel=p) for p in group])
        mu = sum(u*values[p].mean(axis=0) for p,u in zip(group,w,strict=True))
        for m,vec in zip(methods,mu,strict=True):
            row = dict(group=name,method=m,**dict(zip(METRICS,vec,strict=True)))
            row["second_no_leaf"] = (row["second_no_leaf"]/(1-row["leaf_pct"]/100)
                                     if row["leaf_pct"]<100 else "")
            row["second_issued_acc"] = (100*row["second_ok"]/row["second_coverage"]
                                        if row["second_coverage"] else "")
            est.append(row)
        for k in ("second_u1","u1","second_half","second_u2"):
            col = METRICS.index(k)
            draws = sum(u*(boots[p]@values[p][:,:,col]) for p,u in zip(group,w,strict=True))
            i = methods.index("learned")
            for ref in REFS:
                j = methods.index(ref)
                delta = mu[i,col]-mu[j,col]
                l2,lo,hi,h2 = np.percentile(draws[:,i]-draws[:,j],[1.25,2.5,97.5,98.75])
                ci.append(dict(group=name,metric=k,ref=ref,delta=delta,lo95=lo,hi95=hi,
                               lo975=l2,hi975=h2))
    return est,ci


def rounded(rows):
    return [{k:round(float(v),8) if isinstance(v,(float,np.floating)) else v
             for k,v in row.items()} for row in rows]


def run():
    params = json.loads((ROOT/"weights.json").read_bytes())
    assert tuple(params["panels"])==h.OLD
    records,inventory = [],[]
    for p in h.ALL+PRIMARY+EXTRA:
        records.extend(runs(p,params))
        rows = dataset([p])
        keys = Counter(r["uid"] for r in rows)
        inventory.append(dict(panel=p,family=family(p),pairs=len(rows),seeds=len(rows)//12,
                              distinct_targets=len(keys),times_max=max(keys.values())))
    print("Previously computed records verified:",previous_check(records))
    summaries,contrasts = tables(records)
    write(ROOT/"inventory.csv",inventory)
    write(ROOT/"runs.csv",rounded([{**row, "second_no_leaf":row["second_no_leaf"]/(1-row["leaf_pct"])
                          if row["leaf_pct"]<1 else ""} for row in records]))
    write(ROOT/"results.csv",rounded(summaries))
    write(ROOT/"comparisons.csv",rounded(contrasts))
    for group in (*POOLS,*PRIMARY,*EXTRA):
        print(group, [(r["method"],round(r["second_u1"],2)) for r in summaries if r["group"]==group])


if __name__=="__main__":
    run()
