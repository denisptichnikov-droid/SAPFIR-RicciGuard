"""Unsupervised 64-candidate generator with question-specific edge attributes."""
from pathlib import Path
import numpy as np
from route22 import bm, Mentions, tokens, words
from bridge23 import Paths
from conditional22 import windows, link_features, stem
from learn22 import features
from base import data
from summary23 import cluster
import hashlib, time, sys, json, re, unicodedata

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]

def key(q):
    return digest(' '.join(tokens(q)))

class Build:
    def __init__(self,docs,D,sizes):
        self.docs=docs
        self.D,self.sizes=D,sizes
        self.G=Mentions(docs)
        self.windows=windows(self.G,docs)
        self.graph=Paths(docs,self.G,D)
        self.sub=self.graph.inv.T.tocsr()
        self.st=[set(stem(x) for x in words(doc)) for doc in docs]
        self.tt=[set(stem(x) for x in words(doc.split("\n")[0])) for doc in docs]
        from sklearn.feature_extraction.text import CountVectorizer
        v=CountVectorizer(analyzer=words,binary=False,dtype=np.float32)
        X=v.fit_transform(docs)
        length=np.asarray(X.sum(axis=1)).ravel()
        df=np.asarray((X>0).sum(axis=0)).ravel()
        self.v=v
        self.idf=np.log((len(docs)+1)/(df+.5))
        self.terms=dict(zip(v.get_feature_names_out(),self.idf))
        den=1.2*(.25+.75*length/max(1,length.mean()))
        X.data=2.2*X.data/(X.data+np.repeat(den,np.diff(X.indptr)))
        self.bm=X.T.tocsr()

    def create(self,queries,Q,R):
        D,G,H=self.D,self.G,self.graph
        T=self.v.transform(queries)
        T.data[:]=self.idf[T.indices]
        B=(T@self.bm).toarray()
        rows=[]
        for a,q in enumerate(queries):
            d=Q[a]@D.T
            pools,desc,_=H.search(q,d,B[a],self.terms)
            c=pools["similar"]
            plain,_,x,_=features(G,D,q,d,B[a],self.terms,candidate_ids=c)
            r=D[c]@R[a]
            counts=np.zeros((64,64),np.float32)
            local=np.zeros_like(counts)
            for i,j,f in link_features(G,self.windows,c,q,self.terms,D,d):
                counts[i,j]=f[0]*(1 if f[1] else -1)
                local[i,j]=f[8]
            A=H.H[c].copy()
            A.data[np.isin(A.indices,H.vectorizer.transform([q]).indices)]=0
            L=(A@self.sub[c].T).toarray()
            L=np.log1p((L+L.T)/2)
            sem=D[c]@D[c].T
            term={stem(t):float(self.terms.get(t,1.)) for t in words(q)}
            w=np.array(list(term.values()))/(sum(term.values())+1.e-6)
            m=np.array([[t in self.st[j] for t in term] for j in c],float)*w
            title=np.array([[t in self.tt[j] for t in term] for j in c],float)*w
            t=tokens(q)
            caps=[stem(s.lower()) for s in re.findall(r"\b[A-Z][\w]+\b",q)[1:]]
            extra=np.array([[len(set(caps)&self.st[j]),len(set(caps)&self.tt[j]),
                  len(self.tt[j]),len(self.st[j]),len(t),len(caps),int("and" in t),
                  int("or" in t),int("both" in t),int("which" in t),int("who" in t),
                  int("when" in t),int("where" in t)] for j in c])
            flat=np.column_stack([x[:,:56],r,r-x[:,0],desc(c),m.sum(1),title.sum(1),extra]).astype('f')
            rows.append(dict(X=flat,ids=c,sizes=self.sizes[c],sem=sem.astype('e'),lex=L.astype('e'),
                 link=counts.astype('e'),loc=local.astype('e'),m=m.astype('e'),
                 baseline=np.stack([plain[s] for s in ('dense','bm25','anchor')])))
            if (a+1)%250==0:print("PROCESSED",a+1,flush=True)
        width=max(x['m'].shape[1] for x in rows)
        for x in rows:
            x['m']=np.pad(x['m'],((0,0),(0,width-x['m'].shape[1])))
        return {k:np.stack([x[k] for x in rows]) for k in rows[0]}

def run(pool,tag):
    docs,qs,meta=data()
    sha=meta["input_sha256"]
    assert sha==hashlib.sha256(Path("corpus/input.json").read_bytes()).hexdigest()
    blocks=[dict(np.load("part%d.npz"%j)) for j in range(4)]
    assert all(str(b["sha"])==sha for b in blocks)
    assert all(b["first"]==sum(len(c["D"]) for c in blocks[:i]) for i,b in enumerate(blocks))
    D,S=[np.concatenate([b[k] for b in blocks]) for k in ("D","sizes")]
    Q,R=blocks[0]["Q"],blocks[1]["R"]
    assert len(D)==len(docs)==len(S) and len(Q)==len(qs)==len(R)
    start=time.perf_counter()
    obj=Build(docs,D,S)
    mid=time.perf_counter()
    A=obj.create([q["question"] for q in qs],Q,R)
    times=np.array([mid-start,time.perf_counter()-mid])
    print("LOCK",tag,pool,sha,times,A['X'].shape,hashlib.sha256(A['ids'].tobytes()).hexdigest())
    # No support information above this boundary.
    y=np.zeros(A["ids"].shape,np.int32)
    base=[]
    from route22 import pack
    from score import retrieval
    groups=[]; supports=[]; n=[]
    for i,q in enumerate(qs):
        n.append(len(q["support"]))
        assert 1<=n[-1]<=12
        h=[]
        for bit,g in enumerate(q["support"]):
            keep=np.isin(A["ids"][i],g)
            assert not y[i,keep].any()
            y[i,keep]=1<<bit
            h.extend(digest(" ".join(docs[j].casefold().split())) for j in g)
        groups.append(" ".join("p"+z for z in h))
        supports.append(" ".join(h))
        vals=[]
        for row in A["baseline"][i]:
            v=retrieval(q,row,pack(row,S)[0])
            vals.append([v[k] for k in ("complete","recall","complete5","recall5")])
        base.append(vals)
    np.savez_compressed("bank31_%s_%s.npz"%(pool,tag),**A,sha=sha,gold=y,n=n,
        g=cluster(groups),sup=np.array(supports),base=base,
        qid=[digest(str(q["id"])) for q in qs],qid2=[key(q["question"]) for q in qs],times=times)
    print("SAVED",tag,pool,len(y))
if __name__=="__main__":run(*sys.argv[1:])
