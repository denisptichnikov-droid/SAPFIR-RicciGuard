"""An exploratory leave-one-dataset-out audit. Do not select or refit the primary rule."""
import numpy as np
from pathlib import Path
import sys,os,contextlib,json
import graph31, predict31
from stats31 import bootstrap
from emit22 import emit

target=sys.argv[1]
src=Path('benchmark_rag/results31')
assert target in graph31.TAGS
graph31.TAGS=[k for k in graph31.TAGS if k!=target]
# Keep all six exclusions even when two datasets supply labels.
ban=set()
for k in graph31.TAGS+[target]:
    for p in ['OSU','E']:
        z=np.load(f'bank/bank31_{p}_{k}.npz')
        ban.update(z['qid']);ban.update(z['qid2'])
for k in graph31.TAGS:
    z=np.load(f'bank/bank31_D_{k}.npz')
    assert not (set(z['qid'])|set(z['qid2'])) & ban
graph31.emit=lambda path:None
graph31.fitall("bank")
predict31.emit=lambda path:None
summary={}
for i,pool in enumerate(["OSU","E"]):
    predict31.run(pool,target)
    f=f"r31_{pool}_{target}.npz"
    new=np.load(f);old=np.load(src/f)
    assert np.array_equal(new['qid'],old['qid'])
    assert np.array_equal(new['names'],old['names'])
    x,y=[z['values'][:,list(z['names']).index('primary'),:2] for z in [new,old]]
    d,meta=bootstrap(y-x,new['g'],3117+i)
    row=summary[pool]=dict(leave_out=x.mean(0).tolist(),full=y.mean(0).tolist(),
        difference=(y-x).mean(0).tolist(),ci=np.quantile(d,[.025,.975],axis=0).T.tolist())
    print('TRANSFER31',target,pool,row)
    path=Path(f"lodo31_{pool}_{target}.npz")
    np.savez_compressed(path,qid=new["qid"],y=x)
    emit(path)
