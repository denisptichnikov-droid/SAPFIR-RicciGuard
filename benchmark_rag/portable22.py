"""CPU retrieval demo. No training labels, link-window encodings or external chat calls.
One line per document: {"title":"...", "text":"..."}.
Run from the root with PYTHONHASHSEED=0 for repeatable term summation.
"""
import argparse
from contextlib import redirect_stdout
import sys
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from base import encoder
from conditional22 import windows,link_features,assemble
from learn22 import features
from route22 import words, Mentions
from windows22 import mask_question
from views22 import select

def infer(trees,x):
    if not np.all(np.isfinite(x)):raise ValueError("Non-finite features")
    z=np.full(len(x),trees["intercept"],np.float64)
    def visit(t,k,rows):
        if not len(rows):return
        n=t[k]
        if len(n)==1:
            z[rows]+=n[0]
            return
        f,v,left,right=n
        side=x[rows,f].astype(np.float64)<=v
        visit(t,left,rows[side])
        visit(t,right,rows[~side])
    rows=np.arange(len(x))
    for t in trees["trees"]:
        visit(t,0,rows)
    return expit(z)

class Index:
    def __init__(self,docs,weights,embedder=None,D=None):
        """Pass documents as a list of title-newline-body strings. Returned indices are zero-based."""
        if len(docs)<64:raise ValueError("The fixed candidate pool requires at least 64 documents")
        self.docs=docs
        if not docs or any("\n" not in p for p in docs):raise ValueError("title and body required")
        self.embedder=embedder
        if D is None:
            self.embedder=embedder if embedder is not None else encoder()
            D=self.embedder.encode(docs,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
        self.D=D
        self.G=Mentions(docs)
        self.W=windows(self.G,docs)
        with gzip.open(weights,"rt",encoding="utf-8") as f:self.weights=json.load(f)
        self.v=CountVectorizer(analyzer=words,binary=False,dtype=np.float32)
        X=self.v.fit_transform(docs)
        length=np.asarray(X.sum(axis=1)).ravel()
        den=1.2*(.25+.75*length/max(1,length.mean()))
        df=np.asarray((X>0).sum(axis=0)).ravel()
        self.idf=np.log((len(docs)+1)/(df+.5))
        self.terms=dict(zip(self.v.get_feature_names_out(),self.idf))
        X.data=2.2*X.data/(X.data+np.repeat(den,np.diff(X.indptr)))
        self.bm=X.T.tocsr()

    def search(self,questions,Q=None,R=None):
        if not questions:return []
        if Q is None:
            if self.embedder is None:raise ValueError("Need an encoder")
            q=questions+[mask_question(self.G,x) for x in questions]
            emb=self.embedder.encode(q,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
            Q,R=np.split(emb,2)
        assert len(Q)==len(R)==len(questions)
        T=self.v.transform(questions)
        T.data[:]=self.idf[T.indices]
        B=(T@self.bm).toarray()
        ids=[]; X=[]; vals=[]; ij=[]
        for a,q in enumerate(questions):
            d=Q[a]@self.D.T
            _,c,x,_=features(self.G,self.D,q,d,B[a],self.terms)
            for i,j,f in link_features(self.G,self.W,c,q,self.terms,self.D,d):
                ij.append((a,i,j))
                vals.append(f)
            ids.append(c)
            X.append(x)
        X=np.array(X,dtype=np.float32)
        rd=np.stack([self.D[c]@r for c,r in zip(ids,R)])
        V=np.concatenate([X[:,:,:56],rd[:,:,None],(rd-X[:,:,0])[:,:,None]],axis=-1).astype(np.float32)
        p=infer(self.weights["vertex"],V.reshape(-1,58)).reshape(V.shape[:2])
        if not ij:
            return [c[np.argsort(-v,kind="stable")[:5]].tolist() for c,v in zip(ids,p)]
        A=dict(X=X,ij=np.asarray(ij,dtype=np.int32),E=np.array(vals,dtype=np.float32))
        link=infer(self.weights["link"],assemble(A,"local"))
        selected=select(p,(*A["ij"].T,link))
        return [c[s].tolist() for s,c in zip(selected,ids)]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("documents",type=Path)
    p.add_argument("question")
    p.add_argument("--weights",type=Path,default=Path(__file__).parent/"results22"/"pooled.json.gz")
    args=p.parse_args()
    docs=[json.loads(line) for line in args.documents.read_text(encoding="utf-8").splitlines() if line.strip()]
    with redirect_stdout(sys.stderr):
        idx=Index([r["title"].strip()+"\n"+r["text"] for r in docs],args.weights)
    print(json.dumps([{**docs[j],"index":j} for j in idx.search([args.question])[0]],ensure_ascii=False))
