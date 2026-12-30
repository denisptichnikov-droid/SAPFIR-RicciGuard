"""Graph ranker trained on D. Identical forward path for CI and the CLI."""
from pathlib import Path
import numpy as np
from itertools import combinations
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import GroupKFold
from portable22 import infer
from export22 import export
import json,gzip,sys,time,hashlib
from emit22 import emit

TAGS=['musique','2wikimultihopqa','hotpotqa']
K=16
I,J=np.triu_indices(K,1)
F=np.array(list(combinations(range(K),5)))
L,R=np.triu_indices(5,1)
NODE=['X','sem','lex','link','loc','m','sizes']
def take(x,r):
    return x[np.arange(len(r))[:,None],r]
def rank(x):
    return np.argsort(-x,axis=1,kind="stable")
def crop(A,idx):
    return {k:x[idx] for k,x in A.items()}
def load(root,pool,tag):
    return dict(np.load(Path(root)/f"bank31_{pool}_{tag}.npz"))
def concat(rows):
    width=max(a['m'].shape[2] for a in rows)
    return {k:np.concatenate([np.pad(a[k],((0,0),(0,0),(0,width-a[k].shape[2]))) if k=='m'
        else a[k] for a in rows]) for k in rows[0]}

def graph(A,prob):
    order=rank(prob)[:,:K]
    p=take(prob,order)
    X=take(A['X'],order)
    def square(k):
        return A[k][np.arange(len(order))[:,None,None],order[:,:,None],order[:,None,:]].astype('f')
    s,h,l,c=map(square,['sem','lex','link','loc'])
    m=take(A['m'],order).astype('f')
    shared=(np.sqrt(m)@np.sqrt(m).transpose(0,2,1))
    cov=m.sum(2)
    extra=np.maximum(0,cov[:,None,:]-shared)
    gap=np.sqrt(extra*extra.transpose(0,2,1))
    mask=(1.-np.eye(K,dtype='f'))
    self_h=np.diagonal(h,axis1=1,axis2=2).copy()
    norm=h-.5*(self_h[:,None,:]+self_h[:,:,None])
    h*=mask;s*=mask
    pos=p[:,None,:]
    # Off-question terms, competition and non-returning length-two paths.
    weight=np.maximum(1.-np.exp(-np.expm1(h)/32.),np.abs(l))
    utility=weight*(.12+extra)*mask
    msg=utility*pos
    two=np.max(msg[:,:,:,None]*msg[:,None,:,:],axis=2)*mask
    left=np.arange(K)[None,:]+np.zeros_like(p)
    g=[p, left, p-p[:,0,None], p-p[:,4,None], p/(p.sum(1,keepdims=True)+.01),
       np.broadcast_to(p.sum(1,keepdims=True),p.shape),cov,self_h]
    edge=[s,h,norm,l,l.transpose(0,2,1),c,c.transpose(0,2,1),extra,extra.transpose(0,2,1),
          shared,gap,weight,utility,two]
    for a in [h,s,weight,utility,abs(l),c,gap,weight*gap,two]:
        a=a*mask
        v=a*pos
        best=v.argmax(2)
        g.extend([a.max(2),v.max(2),v.sum(2),take(p,best),
                  np.take_along_axis(extra,best[:,:,None],2)[:,:,0]])
        e=v/(.02+v.sum(2,keepdims=True))
        edge.extend([e,e.transpose(0,2,1)])
    summary=np.stack(g,axis=2).astype('f')
    node=np.concatenate([X,summary],axis=-1)
    keep=[0,1,2,3,4,5,7,9,10,11,12,13,14,15,16,18,19,56,57,58,59,61,62,64,65]
    end=np.concatenate([X[:,:,keep],summary[:,:,:8]],axis=-1)
    edge=np.stack([a[:,I,J] for a in edge],axis=2)
    pair=np.concatenate([end[:,I],end[:,J],edge],axis=2).astype('f')
    return order,node,pair

def local(X):
    # No graph aggregates or document-pair scores at the learning stage.
    return X[:,:,list(range(18))+[56,57,58,59,60]+list(range(114,X.shape[2]))]

def fit(x,y,leaves,rounds):
    assert x.shape[:2]==y.shape and np.isfinite(x).all()
    est=HGB(learning_rate=.087,max_iter=rounds,max_leaf_nodes=leaves,
            min_samples_leaf=55,l2_regularization=1.6,max_bins=128,
            early_stopping=False,random_state=3126)
    return est.fit(x.reshape(-1,x.shape[-1]),y.ravel().astype(int))

def score(tree,x):
    return infer(tree,x.reshape(-1,x.shape[-1])).reshape(x.shape[:2])

def freeze(x,y,leaves,rounds):
    model=fit(x,y,leaves,rounds)
    m=export(model)
    check=x[:64]
    assert np.allclose(model.predict_proba(check.reshape(-1,x.shape[-1]))[:,1],
                   score(m,check).ravel(),atol=1.e-10,rtol=0.)
    return m

def fitall(root):
    # Only use question keys from the two evaluation pools in the exclusion mask.
    banned=set()
    for tag in TAGS:
        for pool in ['OSU','E']:
            with np.load(Path(root)/f"bank31_{pool}_{tag}.npz") as a:
                banned.update(a['qid']); banned.update(a['qid2'])
    rows=[]; gens=[]; ids=[]; sup=set()
    for tag in TAGS:
        a=load(root,'D',tag)
        ok=~np.isin(a['qid'],list(banned)) & ~np.isin(a['qid2'],list(banned))
        print("TRAIN",tag,len(ok),int(ok.sum()),"removed",int(sum(~ok)))
        ids.extend(a['qid'][ok]);gens.extend(a['qid2'][ok])
        for h in a['sup'][ok]:sup.update(h.split())
        rows.append({k:a[k][ok] for k in NODE+['gold']})
    A=concat(rows);del rows
    y=A.pop('gold')
    X=A["X"]; p=np.empty(y.shape)
    m={}
    print("SHAPE",X.shape)
    m['local']=freeze(local(X),y>0,12,105)
    m['base']=freeze(X,y>0,15,130)
    for i,(tr,va) in enumerate(GroupKFold(4).split(X,groups=gens)):
        est=fit(X[tr],y[tr]>0,15,130)
        p[va]=est.predict_proba(X[va].reshape(-1,X.shape[-1]))[:,1].reshape(len(va),-1)
        print("OOF",i,len(tr),len(va))
    seq=[]
    for a in range(0,len(y),96):
        sl=slice(a,a+96)
        seq.append(graph(crop(A,sl),p[sl]))
    order,node,pair=[np.concatenate(z) for z in zip(*seq)]
    del seq
    labels=take(y,order)
    good=(labels[:,I]>0)&(labels[:,J]>0)&(labels[:,I]!=labels[:,J])
    print("LEARN",node.shape,pair.shape,good.sum())
    m["node"]=freeze(node,labels>0,13,110)
    m["pair"]=freeze(pair,good,16,145)
    path=Path("model31.json.gz")
    path.write_bytes(gzip.compress(json.dumps(m,separators=(',',':')).encode(),mtime=0))
    np.savez_compressed("training31.npz",qid=ids,qid2=gens,sup=sorted(sup))
    print("LOCKED MODEL",len(ids),len(sup),hashlib.sha256(path.read_bytes()).hexdigest())
    emit(path)
