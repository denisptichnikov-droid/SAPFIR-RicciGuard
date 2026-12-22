"""Batch CPU inference for the frozen chain rule. Returns five ranked article IDs and an audit trace."""
import argparse
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import numpy as np
from gate24 import TitleGate
from portable22 import Index as Prior
from portable23 import Index as Joint
from windows22 import mask_question
from base import encoder

class ChainIndex:
    def __init__(self,docs):
        self.gate=TitleGate(docs)
        self.model=encoder()
        D=self.model.encode(docs,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
        self.old=Prior(docs,Path(__file__).parent/"results22"/"musique.json.gz",D=D)
        self.new=Joint(docs,D=D)

    def search(self,questions):
        if not questions:return []
        seq=list(questions)+[mask_question(self.old.G,q) for q in questions]
        Q,R=np.split(self.model.encode(seq,batch_size=64,normalize_embeddings=True,
                                        show_progress_bar=False),2)
        return self.from_vectors(questions,Q,R)

    def from_vectors(self,questions,Q,R):
        # If no unique multi-token title is explicit, chain cannot select the old route.
        eligible=[i for i,q in enumerate(questions)
                  if any(len(k)>=2 and self.gate.count[k]==1 for k in self.gate.matches(q))]
        picked={}
        paths=["new_only"]*len(questions)
        if eligible:
            old=self.old.search([questions[i] for i in eligible],Q[eligible],R[eligible])
            for i,row in zip(eligible,old):
                if self.gate.variants(questions[i],row)[1]:
                    paths[i]="old_only"
                    picked[i]=row
                else:
                    paths[i]="old_then_new"
        use=[i for i in range(len(questions)) if i not in picked]
        if use:
            new=self.new.search([questions[i] for i in use],Q[use],R[use])
            picked.update(zip(use,new))
        return [dict(path=paths[i],indices=picked[i],complete_prefix=len(self.new.packed(picked[i])),
                     context_token_cap=1024) for i in range(len(questions))]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("corpus",type=Path)
    p.add_argument("questions",nargs="+")
    a=p.parse_args()
    records=[json.loads(line) for line in a.corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs=[r["title"].strip()+"\n"+r["text"] for r in records]
    with redirect_stdout(sys.stderr):
        result=ChainIndex(docs).search(a.questions)
    for q,r in zip(a.questions,result):
        r.update(question=q,documents=[records[i] for i in r["indices"]])
        print(json.dumps(r,ensure_ascii=False))
