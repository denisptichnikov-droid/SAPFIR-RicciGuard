"""Capture the same 14 documents, pair matrices and unary signals for every treatment.
Question labels enter only after the shortlist and its descriptors have been fixed.
The training partition uses out-of-fold predictions for the historical MuSiQue labels.
"""
from pathlib import Path
import numpy as np
import sys,hashlib
from base import data
from rank23 import boost,columns,bank
from route22 import words,top
from sets23 import out_of_fold
from features23 import collect
from portable22 import Index as Base,infer
from conditional22 import assemble
from bridge23 import Paths
from summary23 import cluster

K=14
def view(G,graph,q,D,idf,ids,p,u):
    terms={word:idf.get(word,0.) for word in words(q)}
    m=np.array([[terms[t] if t in G.body[j] else 0 for t in terms] for j in ids])
    m=m/(sum(terms.values())+1.e-6)
    H=graph.H[ids].copy()
    H.data[np.isin(H.indices,graph.vectorizer.transform([q]).indices)]=0.
    lex=(H@graph.sub[ids].T).toarray()
    pair=1-np.exp(-(lex+lex.T)*.5/32.)
    title=np.array([[int(v in G.edges[i]) for v in ids] for i in ids],np.int8)
    assert np.array_equal(title,title.T)
    sem=D[ids]@D[ids].T
    return (p.clip(.00001,.99999),u,sem,pair,title,m)

def make(docs,questions,D,Q,R,S,train=None):
    idx=Base(docs,Path(__file__).parent/"results23"/"musique23.json.gz",D=D)
    G=idx.G
    graph=Paths(docs,G,D)
    graph.sub=graph.inv.T.tocsr()
    if train is None:
        T=idx.v.transform(questions)
        T.data[:]=idx.idf[T.indices]
        b=collect(docs,G,D,Q,R,(T@idx.bm).toarray(),idx.terms,questions,"similar")
        X=columns(b,"all")
        p=infer(idx.weights["vertex"],X.reshape(-1,X.shape[-1])).reshape(len(questions),64)
        u=boost(p,b["ij"],infer(idx.weights["link"],assemble(b,"local"))) if len(b["ij"]) else p
    else:
        b=train
        p,u=out_of_fold(b)
    rows=[];indices=[]
    for i,q in enumerate(questions):
        order=top(u[i],K)
        ids=b["ids"][i,order]
        rows.append(view(G,graph,q,D,idx.terms,ids,p[i,order],u[i,order]))
        indices.append(ids)
    out={}
    for name,l in zip(["p","u","sem","lex","title","m"],zip(*rows)):
        if name=="m":
            out["nq"]=np.array([a.shape[1] for a in l],np.int16)
            l=[np.pad(a,((0,0),(0,max(out["nq"])-a.shape[1]))) for a in l]
        out[name]=np.stack(l)
    ids=np.stack(indices).astype(np.int32)
    out["sizes"]=S[ids]
    return out,ids

def run(tag,j):
    docs,qs,info=data()
    sha=info["input_sha256"]
    assert sha==hashlib.sha256(Path("corpus/input.json").read_bytes()).hexdigest()
    train=None
    if tag=="train":
        train=bank("bank/features23.npz")
        a=np.load("arrays/features.npz")
        assert sha==str(a["sha"])==str(train["sha"]) and len(qs)==1000
        D,Q,S=a["D"],a["Q"],a["sizes"]
        R=None
        sl=slice(0,len(qs))
    else:
        assert tag==info["dataset"]
        blocks=[dict(np.load("part%d.npz"%k)) for k in range(4)]
        assert all(str(b["sha"])==sha for b in blocks)
        assert all(b["first"]==sum(len(c["D"]) for c in blocks[:i]) for i,b in enumerate(blocks))
        D,S=[np.concatenate([b[k] for b in blocks]) for k in ("D","sizes")]
        sl=slice(j*len(qs)//4,(j+1)*len(qs)//4)
        Q,R=blocks[0]["Q"][sl],blocks[1]["R"][sl]
    assert len(D)==len(docs)==len(S) and len(Q)==len(qs[sl])
    texts=[q["question"] for q in qs[sl]]
    A,ids=make(docs,texts,D,Q,R,S,train)
    if train is None:
        from gate24 import TitleGate
        from route22 import pack
        prior=Base(docs,Path(__file__).parent/"results22"/"musique.json.gz",D=D)
        old=prior.search(texts,Q,R)
        gate=TitleGate(docs)
        A["keep"]=np.array([gate.variants(q,row)[1] for q,row in zip(texts,old)])
        t=prior.v.transform(texts)
        t.data[:]=prior.idf[t.indices]
        b=(t@prior.bm).toarray()
        dense=[top(q@D.T) for q in Q]
        lex=[top(v) for v in b]
        ids0=np.array([old,dense,lex])
    print("LOCKED",tag,j,sha,hashlib.sha256(ids.tobytes()+A["p"].tobytes()).hexdigest())
    # Represent each support group by a bit, including cases with aliases.
    gold=np.zeros(ids.shape,np.int32)
    n=[]
    for i,q in enumerate(qs[sl]):
        n.append(len(q["support"]))
        assert 1<=n[-1]<=28
        for bit,g in enumerate(q["support"]):
            keep=np.isin(ids[i],g)
            assert not gold[i,keep].any()
            gold[i,keep]=1<<bit
    if train is None:
        from score import retrieval
        def measure(q,row):
            y=retrieval(q,row,pack(row,S)[0])
            return [y["complete"],y["recall"]]
        A["other"]=np.array([[measure(q,model[i]) for model in ids0] for i,q in enumerate(qs[sl])])
    keys=[" ".join(["p"+str(x) for group in q["support"] for x in group]+
                   ["a"+str(x) for x in q.get("atoms",[])]) for q in qs]
    refs=[hashlib.sha256(q["id"].encode()).hexdigest()[:16] for q in qs[sl]]
    np.savez_compressed("bank26_%s_%d.npz"%(tag,j),**A,sha=sha,qid=refs,component=cluster(keys)[sl],
             gold=gold,n=n,indices=ids,cross=[q.get("cross",0) for q in qs[sl]])
    print("BANK",tag,j,len(qs[sl]),len(docs),A["m"].shape)

if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]))
