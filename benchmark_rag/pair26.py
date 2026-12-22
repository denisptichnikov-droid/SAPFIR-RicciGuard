"""Apply the frozen pair model to 64+ documents. Sorted output and packed prefix."""
from portable23 import Index as FullIndex,DEFAULT
from portable22 import infer
from conditional22 import link_features,assemble
from learn22 import features
from route22 import top
from rank23 import boost,columns
from bank26 import view,K
from study26 import direct
import argparse,sys,gzip,json
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
PAIR=Path(__file__).parent/"results26"/"pair26.json.gz"

class Index(FullIndex):
    def __init__(self,docs,weights=DEFAULT,*,embedder=None,D=None,sizes=None):
        super().__init__(docs,weights,embedder=embedder,D=D,sizes=sizes)
        self.pair=json.loads(gzip.decompress(PAIR.read_bytes()))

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
        rows=[]
        current=[]
        for a,q in enumerate(questions):
            order=top(u[a],K)
            c=ids[a][order]
            current.append(c)
            rows.append(view(self.G,self.paths,q,self.D,self.terms,c,p[a,order],u[a,order]))
        out={"sizes":self.sizes[np.stack(current)]}
        for name,values in zip(["p","u","sem","lex","title","m"],zip(*rows)):
            if name=="m":
                out["nq"]=np.array([x.shape[1] for x in values],np.int16)
                values=[np.pad(x,((0,0),(0,max(out["nq"])-x.shape[1]))) for x in values]
            out[name]=np.stack(values)
        selected,_=direct(self.pair["model"],out,self.pair["columns"])
        picks=[c[s].tolist() for c,s in zip(current,selected)]
        return list(zip(picks,current,ids)) if detail else picks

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
