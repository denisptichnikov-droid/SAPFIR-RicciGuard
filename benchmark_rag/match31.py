"""Post-hoc sensitivity to usage of the finite token budget.

Keep the primary ranking fixed. Truncate at the *realized* token count
of HippoRAG 2 on each question. Only use gold after choosing the prefix.
"""
from pathlib import Path
import numpy as np
from stats31 import original,bootstrap,ROOT,TAGS
from emit22 import emit
import json

def lengths(tag):
    a=np.load(f'bank/bank31_OSU_{tag}.npz')
    results=np.load(ROOT/f'results31/r31_OSU_{tag}.npz')
    assert np.array_equal(a['qid'],results['qid'])
    match=a['ids'][:,None,:]==results['ids'][:,:,None]
    assert np.all(match.sum(2)==1)
    ix=match.argmax(2)
    s=a['sizes'][np.arange(len(ix))[:,None],ix,np.arange(5)].cumsum(1)
    h=a['gold'][np.arange(len(ix))[:,None],ix]
    counts=np.array([[int(t).bit_count() for t in r] for r in np.bitwise_or.accumulate(h,axis=1)])
    need=np.where(counts==a['n'][:,None],s,10**7).min(1)
    hits=results['values'][:,list(results['names']).index('primary'),0]
    assert np.array_equal(need<=1024,hits)
    return {tag+'_s':s,tag+'_need':need,tag+'_g':results['g'],tag+'_q':a["qid"]}

def compute(path):
    ar,_=original(ROOT/'results31')
    a=np.load(path)
    samples=[];vals=[];out={}
    for i,tag in enumerate(TAGS):
        hip=np.array([ar[tag,'hippo'][x] for x in a[tag+'_q']])
        limits=hip[:,-1]
        s=a[tag+'_s'];need=a[tag+'_need']
        used=np.where(s<=limits[:,None],s,0).max(1)
        assert np.all(used<=limits)
        x=(need<=limits)
        dif=x-hip[:,0]
        d,_=bootstrap(dif[:,None],a[tag+'_g'],40231+i)
        samples.append(d)
        vals.append([x.mean(),hip[:,0].mean(),dif.mean(),used.mean(),limits.mean(),(used==0).mean()])
        out[tag]=vals[-1]+np.quantile(d,[.025,.975]).tolist()
    out['macro']=np.mean(vals,0).tolist()+np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist()
    print("MATCHED31",out)
    return out

if __name__=='__main__':
    d={}
    for t in TAGS:d.update(lengths(t))
    path=Path('matched31.npz')
    np.savez_compressed(path,**d)
    compute(path)
    emit(path)
