"""Conditional safety check for a two-source task. No label enters the rule."""
import numpy as np
from deterministic31 import worst_ratio
from safe31 import policy
from predict31 import components,take,F,L,R

S=F[F[:,-1]<14]
OPTIONS=np.array([[0,1,2+3*i,3+3*i,4+3*i] for i in range(4)])
def check(d,sizes,preferred):
    # Compare against the best set of five among all fourteen items.
    # A shorter prefix can also pass by the elementary degree-sum bound.
    idx=np.argsort(-d,kind='stable')
    e=d[idx]
    upper=min(e[:5].sum()/2,e[:5].sum()-e[0],1-e[5])
    unit=np.array([1.,0.,0.,0.])
    def kept(row):
        return row[sizes[row,np.arange(5)].cumsum()<=1024]
    def can(row):
        u=kept(row)
        if len(u)==5:
            return worst_ratio(d,row)>=.2
        return d[u].sum()-1>=.2*upper
    if can(preferred):
        return np.tile(preferred,(4,1)),unit,1
    picks=idx[OPTIONS]
    if can(picks[0]):
        return picks,unit,2
    if all(len(kept(row))==5 for row in picks):
        return picks,policy(e),3
    # Uniform mixture covers each anchor edge at least once except
    # for edges to a missing endpoint. Subtract their possible mass.
    chosen=[kept(row) for row in picks]
    if all(len(row)>=2 for row in chosen):
        missing=np.setdiff1d(np.arange(14),np.concatenate(chosen))
        b=(e[:2].sum()-d[missing].sum())/4
        a=max(0.,d[chosen[0]].sum()-1)
        if b>=upper/5 and b>a:
            alpha=(b-upper/5)/(b-a)
            return picks,alpha*unit+(1-alpha)/4,4
    # Preserve the result but do not claim a guarantee when the test fails.
    return np.tile(preferred,(4,1)),unit,0

def choices(m,A):
    seq,v,adj,_=components(m,A)
    seq=seq[:,:14]
    v=v[:,:14];v/=v.sum(1,keepdims=True)
    adj=adj[:,:14,:14]
    adj=2*adj/adj.sum((1,2),keepdims=True)
    d=adj.sum(2)
    size=take(A["sizes"],seq)
    mask=size[:,S,np.arange(5)].cumsum(2)<=1024
    utility=.45*(v[:,S]*mask).sum(2)+.55*(adj[:,S[:,L],S[:,R]]*mask[:,:,R]).sum(2)
    pref=S[utility.argmax(1)]
    r,p,b=map(np.stack,zip(*(check(*row) for row in zip(d,size,pref))))
    assert p.min()>=-1.e-12 and np.allclose(p.sum(1),1)
    return seq[np.arange(len(seq))[:,None,None],r],p,b,take(seq,pref)

def review():
    import json,gzip
    from graph31 import load,crop,TAGS,NODE
    from retrieve31 import DEFAULT
    from predict31 import assess
    from emit22 import emit
    from pathlib import Path
    from stats31 import bootstrap
    m=json.loads(gzip.decompress(DEFAULT.read_bytes()))
    folder=DEFAULT.parent
    pack=np.load(folder.parent/'results30'/'transfer30.npz')
    table={}
    for i,tag in enumerate(TAGS):
        a=load('bank','E',tag)
        key={v:j for j,v in enumerate(a['qid'])}
        idx=[key[q] for q in pack[tag+'_qid']]
        assert len(idx)==sum(a['n']==2)
        z={k:a[k][idx] for k in NODE+['gold','n']}
        A={k:z[k] for k in NODE}
        batches=[choices(m,crop(A,slice(j,j+32))) for j in range(0,len(idx),32)]
        sel,p,code,pref=map(np.concatenate,zip(*batches))
        hits=np.column_stack([assess(z,sel[:,r,:])[0][:,0] for r in range(4)])
        new=(p*hits).sum(1)
        old=np.array([policy(d) for d in pack[tag+'_d']])
        before=(old*pack[tag+'_kept']).sum(1)
        fixed=assess(z,pref)[0][:,0]
        u=np.load(folder/f'r31_E_{tag}.npz')
        assert np.array_equal(u['qid'],a['qid'])
        main=u['values'][idx,list(u['names']).index('primary'),0]
        dif=np.stack([new-before,new-fixed,new-main],axis=1)
        b,_=bootstrap(dif,a['g'][idx],317+i)
        data=dict(n=len(p),old=before.mean(),new=new.mean(),fixed=fixed.mean(),
                  primary=main.mean(),counts=np.bincount(code,minlength=5).tolist(),
                  delta=dif.mean(0).tolist(),ci=np.quantile(b,[.025,.975],axis=0).T.tolist())
        table[tag]=data
        print("GUARD31",tag,data)
    f=Path("guard31.json")
    f.write_text(json.dumps(table,indent=2)+'\n')
    emit(f)
if __name__=="__main__":review()
