"""Exploratory macro contrasts among all five methods. No model or corpus download."""
import itertools
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from summarize import COLS, DATASETS, MAIN, REPS, SEED, read_scores, save, validate

BASE=Path(__file__).resolve().parent
RESULTS=BASE/"results"


def compare(data):
    pairs=list(itertools.combinations(MAIN,2))
    keys=["complete","recall","em","f1"]
    rng=np.random.default_rng(SEED)
    point=[]
    dist=[]
    for d in DATASETS:
        diff=np.column_stack([data[d,m][:,COLS.index(k)]-data[d,c][:,COLS.index(k)]
                              for m,c in pairs for k in keys])
        n=len(diff)
        point.append(diff.mean(axis=0))
        draws=[]
        for i in range(0,REPS,250):
            w=rng.multinomial(n,np.full(n,1/n),size=min(250,REPS-i))
            draws.append((w@diff)/n)
        dist.append(np.vstack(draws))
    delta=np.mean(point,axis=0)
    lo,hi=np.quantile(np.mean(dist,axis=0),[.025,.975],axis=0)
    rows=[]
    for j,(m,c) in enumerate(pairs):
        for a,k in enumerate(keys):
            i=j*len(keys)+a
            rows.append(dict(left=m,right=c,metric=k,delta=delta[i],lo=lo[i],hi=hi[i]))
    return rows


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        with zipfile.ZipFile(RESULTS/"paired_scores.zip") as z:
            for name in z.namelist():
                if name.startswith("scores-") and name.endswith(".csv") and Path(name).name==name:
                    (path/name).write_bytes(z.read(name))
        rows=compare(validate(read_scores(path)))
        save(path/"all_pairs.csv",rows)
        for line in (path/"all_pairs.csv").read_text().splitlines():
            print("PAIR",line)
        if (RESULTS/"all_pairs.csv").exists():
            assert (RESULTS/"all_pairs.csv").read_text()==(path/"all_pairs.csv").read_text()
