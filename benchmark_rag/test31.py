from predict31 import *

if __name__=="__main__":
    rng=np.random.default_rng(42)
    n=42
    a={k:rng.random((n,64,64)) for k in ['sem','lex','link','loc']}
    a.update(X=rng.random((n,64,129)),m=rng.random((n,64,13)),sizes=rng.integers(50,350,(n,64,5)))
    fake={k:dict(intercept=.2,trees=[]) for k in ['base','local','node','pair']}
    ids=predict(fake,a)
    assert ids['primary'].shape==(n,5)
    print("SYNTHETIC", {k:v.shape for k,v in ids.items()})
    for i,arr in enumerate(ids.values()):
        assert (np.diff(np.sort(arr,axis=1),axis=1)>0).all()
        r,c=assess(dict(gold=np.zeros((n,64),int),n=np.zeros(n)+2,sizes=a["sizes"]),arr)
        assert not r.any() and (c<=1024).all()
    from guard31 import choices
    opt,prob,flag,pref=choices(fake,a)
    assert opt.shape==(n,4,5)
    assert np.all((flag>=0)&(flag<=4)) and np.allclose(prob.sum(1),1)
    for k in range(4):assert np.all(np.diff(np.sort(opt[:,k],axis=1),axis=1)>0)
    print("Conditional ranking shape and probabilities passed")
