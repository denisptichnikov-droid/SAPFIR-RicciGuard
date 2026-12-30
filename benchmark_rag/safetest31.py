"""Evaluate without fitting on the frozen shortlists from study 30."""
from pathlib import Path
import numpy as np
import json
from safe31 import policy,certificate
from choice30 import STORE,F

def run(name,d,hit,ref):
    a=np.maximum(0,d[:,:5].sum(1)-1)
    b=d[:,:2].sum(1)/4
    tau=d[:,:5].sum(1)/10
    x=np.ones(len(d))
    ix=a<tau
    x[ix]=(b[ix]-tau[ix])/(b[ix]-a[ix])
    old=(1-x[:,None])*np.ones(4)/4+x[:,None]*np.eye(4)[0]
    new=np.stack([policy(di) for di in d])
    assert np.min(new-old,axis=0)[0]>-1e-10
    s0,s1=((p*hit).sum(1) for p in (old,new))
    assert abs(s0.mean()-ref)<1e-8
    change=s1-s0
    out=dict(n=len(d),top=hit[:,0].mean(),old=s0.mean(),new=s1.mean(),
        ptop0=old[:,0].mean(),ptop1=new[:,0].mean(),improved=int(sum(change>1e-9)),
        harmed=int(sum(change< -1e-9)),additional=int(sum((new[:,0]>=1.-1e-9)&(old[:,0]<1.-1e-9))))
    if name=='QASC721':
        ix=np.random.default_rng(311).integers(len(d),size=(10000,len(d)))
        out['intervals']=[np.quantile(v[ix].mean(1),[.025,.975]).tolist() for v in (change,s1-hit[:,0])]
    print('SAFE',name,out)
    return out

if __name__=="__main__":
    d=np.concatenate([np.load(STORE/f'degrees{i}.npz')['d'] for i in range(3)])
    hit=np.bitwise_or.reduce(np.load(STORE/'truth30.npz')['gold'][:,F],axis=2)==3
    sub=np.load(STORE.parent/'results27'/'study27.npz')['masks'][:,0].astype(bool)
    old=json.loads((STORE/'metrics30.json').read_text())
    out=dict(main=run('QASC721',d[sub],hit[sub],old['primary']['quality'][2]),
        all=run('QASC7533',d,hit,old['all']['quality'][2]))
    z=np.load(STORE/'transfer30.npz')
    for tag,obj in json.loads((STORE/'outside30.json').read_text()).items():
        out[tag]=run(tag,z[tag+'_d'],z[tag+'_kept'],obj['tokens']['quality'][2])
    path=Path('safe31.json')
    path.write_text(json.dumps(out,indent=2)+'\n')
    from emit22 import emit
    emit(path)
