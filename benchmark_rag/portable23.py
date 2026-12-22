"""Search title/body records with exported numeric trees and a fixed context budget."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import numpy as np
from portable22 import Index as BaseIndex, infer
from conditional22 import link_features,assemble
from windows22 import mask_question
from learn22 import features
from route22 import top,pack
from bridge23 import Paths
from rank23 import boost,columns
from sets23 import features as set_features, K, optimize
from generate import Generator

DEFAULT=Path(__file__).parent/"results23"/"musique23.json.gz"

class Index(BaseIndex):
    def __init__(self,docs,weights=DEFAULT,*,embedder=None,D=None,sizes=None):
        """Pass strings separated by a newline after the title."""
        super().__init__(docs,weights,embedder=embedder,D=D)
        self.paths=Paths(docs,self.G,self.D)
        self.paths.sub=self.paths.inv.T.tocsr()
        if sizes is None:
            tok=Generator(n_threads=4,vocab_only=True)
            sizes=np.array([[len(tok._ids(f"[{r}] {p.strip()}\n\n")) for r in range(1,6)]
                            for p in docs],dtype=np.int32)
        if sizes.shape!=(len(docs),5) or np.any(sizes<1):raise ValueError("Invalid token lengths")
        self.sizes=sizes

    def search(self,questions,Q=None,R=None,*,policy="similar",batch=32,detail=False):
        """Ordered zero-based top-five indices. Call packed() for the complete context prefix."""
        if not len(questions):return []
        if batch<1:raise ValueError("batch must be positive")
        if Q is None:
            if self.embedder is None:raise ValueError("No encoder for a new query")
            seq=list(questions)+[mask_question(self.G,x) for x in questions]
            e=self.embedder.encode(seq,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
            Q,R=np.split(e,2)
        if R is None or len(Q)!=len(R) or len(Q)!=len(questions):
            raise ValueError("Both original and masked question vectors are required")
        out=[]
        for start in range(0,len(Q),batch):
            sel=slice(start,start+batch)
            out.extend(self._loop(questions[sel],Q[sel],R[sel],policy,detail))
        return out

    def _loop(self,questions,Q,R,policy,detail):
        T=self.v.transform(questions)
        T.data[:]=self.idf[T.indices]
        B=(T@self.bm).toarray()
        ids=[]; xx=[]; zz=[]; pairs=[]; vals=[]
        for a,q in enumerate(questions):
            d=Q[a]@self.D.T
            pools,desc,_=self.paths.search(q,d,B[a],self.terms)
            c=pools[policy]
            _,_,x,_=features(self.G,self.D,q,d,B[a],self.terms,candidate_ids=c)
            r=self.D[c]@R[a]
            ids.append(c)
            xx.append(x)
            zz.append(np.column_stack([r,r-x[:,0],desc(c)]))
            for i,j,f in link_features(self.G,self.W,c,q,self.terms,self.D,d):
                pairs.append((a,i,j))
                vals.append(f)
        b=dict(X=np.array(xx,dtype=np.float32),Z=np.array(zz,dtype=np.float32),
               ij=np.asarray(pairs,dtype=np.int32),E=np.array(vals,np.float32))
        X=columns(b,"all")
        p=infer(self.weights["vertex"],X.reshape(-1,X.shape[-1])).reshape(len(ids),64)
        if not pairs:u=p
        else:u=boost(p,b["ij"],infer(self.weights["link"],assemble(b,"local")))
        forms=[]; current=[]
        for a,q in enumerate(questions):
            order=top(u[a],K)
            c=ids[a][order]
            current.append(c)
            confidence=p[a,order].clip(.00001,.99999)
            forms.append(set_features(self.G,self.paths,q,self.D,self.terms,c,
                         np.log(confidence/(1-confidence)),confidence))
        v=infer(self.weights["joint"],np.concatenate(forms)).reshape(len(ids),-1)
        w=v/(5.-4.*v)
        w/=w.sum(axis=1,keepdims=True)+1.e-12
        picks=[c[optimize(h,self.sizes[c])].tolist() for h,c in zip(w,current)]
        return list(zip(picks,current,ids)) if detail else picks

    def packed(self,row):
        n,_=pack(row,self.sizes)
        return row[:n]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("documents",type=Path)
    parser.add_argument("question")
    parser.add_argument("--weights",type=Path,default=DEFAULT)
    args=parser.parse_args()
    entries=[json.loads(line) for line in args.documents.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs=[r["title"].strip()+"\n"+r["text"] for r in entries]
    with redirect_stdout(sys.stderr):
        idx=Index(docs,args.weights)
        row=idx.search([args.question])[0]
    n=len(idx.packed(row))
    print(json.dumps(dict(documents=[{**entries[j],"index":j} for j in row],
          complete_prefix=n,context_token_cap=1024),ensure_ascii=False))

if __name__=="__main__":
    main()
