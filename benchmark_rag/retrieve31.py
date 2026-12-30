"""Retrieval with fixed CPU models. The reader is used for token lengths only."""
import argparse,sys,gzip,json
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
from bank31 import Build
from predict31 import predict, take
from base import encoder
from windows22 import mask_question
from route22 import pack
from generate import Generator

DEFAULT=Path(__file__).parent/'results31'/'model31.json.gz'

class Index:
    """Pass strings constructed as title + newline + body. All indices are zero-based."""
    def __init__(self,docs,weights=DEFAULT,*,embedder=None,D=None,sizes=None):
        if len(docs)<64 or any('\n' not in x for x in docs):
            raise ValueError('Need 64 or more title-newline-body documents')
        self.embedder=embedder
        if D is None:
            self.embedder=embedder if embedder is not None else encoder()
            D=self.embedder.encode(docs,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
        if sizes is None:
            tok=Generator(n_threads=4,vocab_only=True)
            sizes=np.array([[len(tok._ids(f"[{r}] {p.strip()}\n\n")) for r in range(1,6)]
                            for p in docs],dtype=np.int32)
        if sizes.shape!=(len(docs),5) or np.any(sizes<1) or len(D)!=len(docs):
            raise ValueError("Invalid token lengths or embeddings")
        self.sizes=sizes
        self.engine=Build(docs,D,sizes)
        self.model=json.loads(gzip.decompress(Path(weights).read_bytes()))

    def packed(self,row):
        return list(row[:pack(row,self.sizes)[0]])

    def safe_search(self,questions,Q=None,R=None,*,seed=None,batch=32):
        """Draw once per question. Status 0 means no certificate for this token cap."""
        from guard31 import choices
        if not len(questions):return []
        if batch<1:raise ValueError("batch must be positive")
        if Q is None:
            if self.embedder is None:raise ValueError("Missing query encoder")
            seq=list(questions)+[mask_question(self.engine.G,x) for x in questions]
            e=self.embedder.encode(seq,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
            Q,R=np.split(e,2)
        if R is None or len(Q)!=len(R) or len(Q)!=len(questions):
            raise ValueError("Both original and masked question vectors are required")
        rng=np.random.default_rng(seed)
        out=[]
        for i in range(0,len(Q),batch):
            sel=slice(i,i+batch)
            a=self.engine.create(questions[sel],Q[sel],R[sel])
            rows,p,flags,_=choices(self.model,a)
            for docs,options,probs,flag in zip(a['ids'],rows,p,flags):
                out.append((docs[options[rng.choice(4,p=probs)]].tolist(),int(flag)))
        return out

    def search(self,questions,Q=None,R=None,*,batch=32,controls=False):
        if not len(questions):return {} if controls else []
        if batch<1:raise ValueError("batch must be positive")
        if Q is None:
            if self.embedder is None:raise ValueError("Missing query encoder")
            seq=list(questions)+[mask_question(self.engine.G,x) for x in questions]
            e=self.embedder.encode(seq,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
            Q,R=np.split(e,2)
        if R is None or len(Q)!=len(R) or len(Q)!=len(questions):
            raise ValueError("Both original and masked question vectors are required")
        out={}
        for i in range(0,len(Q),batch):
            sel=slice(i,i+batch)
            a=self.engine.create(questions[sel],Q[sel],R[sel])
            rows=predict(self.model,a,controls)
            for k,row in rows.items():
                out.setdefault(k,[]).extend(take(a['ids'],row).tolist())
            if controls:
                for j,k in enumerate(['dense','bm25','anchor']):
                    out.setdefault(k,[]).extend(a['baseline'][:,j].tolist())
        return out if controls else out['primary']

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("documents",type=Path)
    parser.add_argument("question")
    parser.add_argument("--safe-pair",action="store_true",help="Conditional distributional guarantee inside a shortlist of 14")
    args=parser.parse_args()
    entries=[json.loads(line) for line in args.documents.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs=[r["title"].strip()+"\n"+r["text"] for r in entries]
    with redirect_stdout(sys.stderr):
        idx=Index(docs)
        if args.safe_pair:row,flag=idx.safe_search([args.question])[0]
        else:row,flag=idx.search([args.question])[0],None
    n,cost=pack(row,idx.sizes)
    print(json.dumps(dict(documents=[{**entries[j],"index":j} for j in row],
           complete_prefix=n,conditional_pair_status=flag,context_tokens=cost,context_token_cap=1024),ensure_ascii=False))
if __name__=="__main__":main()
