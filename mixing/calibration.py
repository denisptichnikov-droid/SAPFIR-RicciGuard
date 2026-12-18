"""Exploratory supervised transfer check. Never used by the label-free rules."""
import csv
from io import StringIO
import math
import sys

import numpy as np
from expansion.benchmark import write
from mixing.inputs import HERE
from mixing.queries import read,FIXED
from mixing.rules import TIMES
from mixing.summarize import data,weights,COLS,rnd


def intervals(clock,utility,train_weights):
    """Enumerate all distinct assignments on training panels as C varies.

    Rounding C*clock to nearest grid point changes only at midpoints. Lower
    endpoints are open. At exact ties, the smaller grid entry wins.
    """
    t = np.array(TIMES)
    mid = (t[:-1]+t[1:])/2
    active = train_weights>0
    breaks = np.unique((mid/clock[active,:,None]).ravel().round(12))
    edges = [0.,*breaks,math.inf]
    for lo,hi in zip(edges,edges[1:]):
        c = (lo+hi)/2 if math.isfinite(hi) else 2*lo
        select = np.searchsorted(mid,c*clock,side="left")
        scores = np.take_along_axis(utility,select[:,:,None],axis=-1)[:,:,0]
        yield float(lo),float(hi),float(c),scores.mean(axis=1)


def report():
    scores,profiles,_ = data(*[read(HERE/(p+".csv")) for p in ("runs","components","offgrid")])
    utility = scores[:,:,[COLS[m] for m in FIXED],0]
    groups = dict(weights())
    train,test = groups["old5"],groups["new3"]
    for k in ("t_rel","t_mix"):
        clock = np.array([[float(r[k]) for r in p] for p in profiles])
        candidates = list(intervals(clock,utility,train))
        optimum = max(train@v for _,_,_,v in candidates)
        selected = False
        for lo,hi,c,mu in candidates:
            if train@mu < optimum-1.e-9:
                continue
            yield dict(clock=k,lo_exclusive=round(lo,12),hi_inclusive=round(hi,12),
                       coefficient=round(c,12),chosen=int(not selected),
                       train_u1=rnd(train@mu),new_u1=rnd(test@mu),
                       train_t96=rnd(train@utility[:,:,-2].mean(1)),
                       new_t96=rnd(test@utility[:,:,-2].mean(1)))
            selected = True


def check():
    table = list(report())
    stream = StringIO()
    out = csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(table)
    assert stream.getvalue()==(HERE/"calibration.csv").read_text(encoding="utf-8")


if __name__=="__main__":
    if "--check" not in sys.argv:
        write(HERE/"calibration.csv",report())
    check()
