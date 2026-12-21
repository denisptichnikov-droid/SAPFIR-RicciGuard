"""Label-free text views for links. Use the same frozen MiniLM as for passages."""
from pathlib import Path
import numpy as np
import re
import time
from base import data,encoder
from route22 import Mentions,tokens

def span(words,start,key):
    n=len(key)
    while n>1 and tuple(words[start:start+n])!=key[:n]: n-=1
    return n

def mask_question(G,q):
    seq=tokens(q)
    ends={}
    for j,w,pos in G.match(seq):
        ends[pos]=max(ends.get(pos,0),span(seq,pos,G.title[j]))
    out=[]
    k=0
    while k<len(seq):
        if k in ends:
            out.append("something")
            k+=ends[k]
        else:
            out.append(seq[k])
            k+=1
    return " ".join(out)

def view(G,docs):
    rows={}
    for u,doc in enumerate(docs):
        for h,sent in enumerate(re.split(r"(?<=[.!?])\s+",doc.split("\n",1)[1])):
            s=tokens(sent)
            for v,_,a in G.match(s):
                if u==v or (u,v) in rows:continue
                _,fw,num,pos,_=G.edges[u][v]
                if not fw or num!=h or pos!=a:continue
                n=span(s,a,G.title[v])
                text=" "+" ".join(s[max(0,a-12):a]+["something"]+s[a+n:a+n+12])+" "
                source=" "+" ".join(G.title[u])+" "
                rows[u,v]=text.replace(source," something ").strip()
    assert len(rows)==sum(sum(e[1] for e in row.values()) for row in G.edges)
    return rows

if __name__=="__main__":
    docs,qs,info=data()
    start=time.perf_counter()
    G=Mentions(docs)
    links=view(G,docs)
    chunks=list(dict.fromkeys(links.values()))
    q=[mask_question(G,r["question"]) for r in qs]
    print("VIEWS",len(links),len(chunks),len(q))
    model=encoder()
    w=model.encode(chunks+q,batch_size=128,normalize_embeddings=True,show_progress_bar=False)
    mapping={s:i for i,s in enumerate(chunks)}
    np.savez("windows.npz",ij=np.asarray(list(links)),index=np.array([mapping[x] for x in links.values()]),
             W=w[:len(chunks)],R=w[len(chunks):],sha=info["input_sha256"])
    print("ENCODED",info["dataset"],w.shape,round(time.perf_counter()-start,2))
