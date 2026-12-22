"""Fit only on old OSU data. No document text, IDs or labels on inference."""
from pathlib import Path
import numpy as np
from conditional22 import model,assemble
from learn22 import fit,predict
from route22 import top
from paired22 import write

def bank(path):
    with np.load(path) as a:
        return dict(a)

def columns(b,version):
    x,z=b["X"],b["Z"]
    basic=np.concatenate([x[:,:,:56],z[:,:,:2]],axis=2)
    if version=="base":return basic
    # Extra node overlaps, feedback scores, and 16 summaries of interactions.
    if version=="prf":return np.concatenate([basic,z[:,:,2:7]],axis=2)
    if version=="blind":
        no_shared=[0,3,4,5,6,7,8,9,12,13,14]
        idx=list(range(2,8))+[10+3*j+k for j in no_shared for k in range(3)]
        return np.concatenate([basic,z[:,:,idx]],axis=2)
    if version=="all":return np.concatenate([basic,z[:,:,2:]],axis=2)
    raise ValueError(version)

def edge(a,b):
    q,i,j=a["ij"].T
    use=a["Y"][q,i]>0
    clf=model().fit(assemble(a,"local")[use],a["Y"][q[use],j[use]])
    return clf.predict_proba(assemble(b,"local"))[:,1]

def boost(p,ij,pr):
    q,s,t=ij.T
    positive=np.zeros_like(p)
    arrival=np.zeros_like(p)
    adj=np.zeros((*p.shape,p.shape[1]))
    joint=p[q,s]*pr
    adj[q,s,t]=joint
    np.add.at(arrival,(q,t),joint)
    np.maximum.at(positive,(q,t),p[q,s]*np.maximum(0,pr-p[q,t]))
    second=np.zeros_like(p)
    np.maximum.at(second,(q,t),pr*np.clip(arrival[q,s]-adj[q,t,s],0,1))
    return p+.55*positive+.15*second

def predict_all(a,b,variants=("base","prf","blind","all")):
    assert "Y" not in b and len(a["Y"])==1000
    assert a["policy"]==b["policy"]
    out={}
    link=edge(a,b)
    for version in variants:
        p=predict(fit(columns(a,version),a["Y"]),columns(b,version))
        out[version]=p
        out[version+"+"]=boost(p,b["ij"],link)
    return out

def order(ids,values):
    return np.take_along_axis(ids,np.argsort(-values,axis=1,kind="stable"),axis=1)

def measures(qs,sizes,ranking):
    from score import retrieval
    from route22 import pack
    hits=[]
    for q,r in zip(qs,ranking):
        k,t=pack(r,sizes)
        v=retrieval(q,r[:5],k)
        ceil=lambda n: int(all(set(r[:n]).intersection(g) for g in q["support"]))
        hits.append((v["complete"],v["recall"],v["complete5"],ceil(16),ceil(64),k,t))
    return np.array(hits)

def archived(d):
    from base import data
    docs,qs,info=data()
    z=np.load("arrays/features.npz")
    assert str(z["sha"])==info["input_sha256"]
    return qs,info,z["sizes"]

def dev():
    qs,info,sizes=archived(".")
    assert "split" not in info and len(qs)==1411
    for p in sorted(Path("banks").glob("bank-dev-*")):
        policy=p.name[9:]
        a=bank(p/"features23.npz")
        b=bank(Path("banks")/("bank-fresh-"+policy)/"features23.npz")
        assert str(b["sha"])==info["input_sha256"]
        pred=predict_all(a,b)
        for v,x in pred.items():
            r=order(b["ids"],x)
            data=measures(qs,sizes,r)
            if policy=="old" and v=="base+":assert data[:,0].sum()==436
            print("DEV23",policy,v,*np.round(100*data.mean(0)[:5],3))
    assert len(list(Path("banks").glob("bank-dev-*")))==6

if __name__=="__main__":
    dev()
