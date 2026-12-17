"""Exploratory combination of the two Microsoft runs on the same graph.

Resample 24 paired runs, never individual insertions. Sign symmetry of the
paired differences is a separate null assumption. No multiplicity adjustment.
"""
import csv
from collections import Counter
from pathlib import Path
import numpy as np


def sign_flip_p(d):
    # Dynamic programming enumerates all 2**24 sign vectors with multiplicity.
    freq=Counter({0:1})
    for change in d:
        freq=(Counter({k+change:c for k,c in freq.items()})+
              Counter({k-change:c for k,c in freq.items()}))
    assert sum(freq.values())==2**len(d)
    return sum(c for k,c in freq.items() if abs(k)>=abs(d.sum()))/2**len(d)


def rows(dest):
    index={}
    for path in (Path("results/graphrag/runs.csv"),dest/"runs.csv"):
        with path.open(encoding="utf-8",newline="") as src:
            for r in csv.DictReader(src):
                key=(int(r["seed"]),r["method"])
                assert key not in index and int(r["n"])==20
                index[key]=r
    assert len(index)==240
    w=np.random.default_rng(41312).multinomial(24,[1/24]*24,size=10000)
    pairs=[("t16_pre","leiden"),("flow_pre","leiden"),("t16_pre","flow_pre"),
           ("t16_pre","t16_matched"),("flow_pre","flow_matched")]
    for a,b in pairs:
        for field in ("joint","clean","post","separated"):
            x,y=[np.array([int(index[s,m][field]) for s in range(25001,25025)])
                 for m in (a,b)]
            d=x-y
            lo,hi=np.quantile((w@d)*100/480,[.025,.975])
            yield dict(method=a,ref=b,metric=field,n=480,count=x.sum(),ref_count=y.sum(),
                       delta_pp=f"{d.sum()*100/480:.6f}",lo_pp=f"{lo:.6f}",hi_pp=f"{hi:.6f}",
                       two_sided_sign_flip_p=f"{sign_flip_p(d):.9f}")


if __name__=="__main__":
    dest=Path(__file__).resolve().parent
    records=list(rows(dest))
    with (dest/"combined.csv").open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,records[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
