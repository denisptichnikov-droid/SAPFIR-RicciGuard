"""Fit once on eight old families only. No external graph is opened by this module."""
from collections import Counter
from functools import lru_cache
import hashlib
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from hybrids.summary import family
from transfer.extract import ROOT, GEO, FEATURES, h, dataset

MODELS = {"learned":GEO, "no_w":tuple(m for m in GEO if not m.startswith("w")),
          "augmented":FEATURES}
REG = (1.,.1,.01,.001,.0001)
FAMILIES = tuple(sorted(set(map(family,h.OLD))))


def matrix(rows,fields):
    return np.array([[float(r[k]) for k in fields] for r in rows])


def solve(x,y,w,reg):
    z = x*y[:,None]
    assert np.isclose(w.sum(),1)
    def loss(b):
        margins = z@b
        return (w@np.logaddexp(0.,-margins)+.5*reg*(b@b),
                reg*b-z.T@(w*expit(-margins)))
    fit = minimize(loss,np.zeros(z.shape[1]),method="BFGS",jac=True,options={"gtol":1e-10})
    if not np.isfinite(fit.x).all() or np.linalg.norm(fit.jac)>1e-7:
        raise ArithmeticError(str(fit.message))
    return fit.x


def weights(rows):
    counts = Counter(r["panel"] for r in rows)
    copies = Counter(map(family,counts))
    return np.array([1/(len(copies)*copies[family(r["panel"])]*counts[r["panel"]]) for r in rows])


def train(rows):
    assert set(r["panel"] for r in rows)==set(h.OLD)
    labels = np.array([family(r["panel"]) for r in rows])
    y = np.array([int(r["target"]) for r in rows])
    wt = weights(rows)
    params = {}
    for model,fields in MODELS.items():
        x = matrix(rows,fields)
        @lru_cache(None)
        def coefficients(excluded,reg):
            keep = ~np.isin(labels,excluded)
            return solve(x[keep],y[keep],wt[keep]/wt[keep].sum(),reg)
        fits = {}
        for outer in ("full",*FAMILIES):
            excluded = () if outer=="full" else (outer,)
            def cv(reg):
                scores = []
                for valid in FAMILIES:
                    if valid==outer:
                        continue
                    b = coefficients(tuple(sorted((*excluded,valid))),reg)
                    ix = labels==valid
                    scores.append(np.average(np.logaddexp(0.,-y[ix]*(x[ix]@b)),weights=wt[ix]))
                return np.mean(scores)
            values = [float(cv(reg)) for reg in REG]
            reg = REG[int(np.argmin(np.round(values,12)))]
            b = coefficients(excluded,reg)
            fits[outer] = dict(reg=reg,coefficients=b.round(10).tolist(),loss=values)
        params[model] = dict(features=fields, fits=fits)
    digest = hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    return dict(train_sha256=digest,panels=h.OLD,grid=REG,models=params)


def dump():
    result = train(dataset(h.OLD))
    path = ROOT/"weights.json"
    path.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    for name,obj in result["models"].items():
        print(name,obj["fits"]["full"])
    print("Frozen:",hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    dump()
