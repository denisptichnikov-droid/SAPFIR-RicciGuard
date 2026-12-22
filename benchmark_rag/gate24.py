"""Choose a frozen ranking by exact names. No question labels or corpus identity are inputs."""
from collections import Counter
from route22 import tokens,STOP

def contains(seq,key):
    return any(tuple(seq[i:i+len(key)])==key for i in range(len(seq)-len(key)+1))

class TitleGate:
    def __init__(self,docs):
        self.docs=docs
        self.names=[tuple(tokens(p.split("\n",1)[0])) for p in docs]
        self.count=Counter(self.names)
        self.nameset={s for s in self.count if s and any(t not in STOP for t in s) and
                      (len(s)>1 or (len(s[0])>=3 and not s[0].isdigit()))}

    def matches(self,q):
        seq=tokens(q)
        return {key for i in range(len(seq)) for j in range(i+1,len(seq)+1)
                if (key:=tuple(seq[i:j])) in self.nameset}

    def use_old(self,q):
        return bool(self.matches(q))

    def variants(self,q,old):
        hit=self.matches(q)
        member=[i for i in old if self.names[i] in hit]
        explicit=[i for i in member if len(self.names[i])>=2 and self.count[self.names[i]]==1]
        chain=len(explicit)>=2
        for i in explicit:
            seq=tokens(self.docs[i].split("\n",1)[1])
            for j in old[:2]:
                k=self.names[j]
                if i!=j and self.count[k]==1 and k in self.nameset and contains(seq,k):
                    chain=True
        return [bool(hit),chain,bool(member)]

def route(docs,questions):
    """Batch a single selected search per question, returning zero-based document indices."""
    import numpy as np
    from pathlib import Path
    from base import encoder
    from portable22 import Index as Prior
    from portable23 import Index
    gate=TitleGate(docs)
    which=np.array([gate.use_old(q) for q in questions])
    out=[None]*len(questions)
    model=encoder()
    D=model.encode(docs,batch_size=64,normalize_embeddings=True,show_progress_bar=False)
    for old in [True,False]:
        ids=np.flatnonzero(which==old)
        if not len(ids):continue
        idx=(Prior(docs,Path(__file__).parent/"results22"/"musique.json.gz",embedder=model,D=D)
             if old else Index(docs,embedder=model,D=D))
        for i,row in zip(ids,idx.search([questions[i] for i in ids])):
            out[i]=row
        del idx
    return out
