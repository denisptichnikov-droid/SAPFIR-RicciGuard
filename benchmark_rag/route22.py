"""Question-conditioned retrieval over directed title mentions. Corpus indices
are shared with the earlier benchmark. No relevance fields enter the ranker.
"""
from collections import defaultdict, Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from base import data
from score import retrieval

STOP=set(ENGLISH_STOP_WORDS)|{"did","does","s","year","named","known","film","movie"}
def tokens(s):
    return re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold())

def top(x,k=5):
    return np.argsort(-x,kind="stable")[:k]

def words(s):
    return [w for w in tokens(s) if w not in STOP and len(w)>1]

def bm(docs,queries):
    v=CountVectorizer(analyzer=words,binary=False,dtype=np.float32)
    X=v.fit_transform(docs)
    T=v.transform(queries)
    df=np.asarray((X>0).sum(axis=0)).ravel()
    length=np.asarray(X.sum(axis=1)).ravel()
    den=1.2*(.25+.75*length/max(1,length.mean()))
    X.data=2.2*X.data/(X.data+np.repeat(den,np.diff(X.indptr)))
    idf=np.log((len(docs)+1)/(df+.5))
    T.data[:]=idf[T.indices]
    return (T @ X.T).toarray(),dict(zip(v.get_feature_names_out(),idf))

class Mentions:
    def __init__(self,docs):
        self.n=len(docs)
        self.trie={}
        self.title=[]
        for i,p in enumerate(docs):
            name=p.split("\n",1)[0]
            key=tuple(tokens(name))
            self.title.append(key)
            for alias,weight in [(key,1.),(tuple(tokens(re.sub(r"\s*\([^()]*\)\s*$","",name))),.65)]:
                if not alias or (len(alias)==1 and (len(alias[0])<3 or alias[0] in STOP or alias[0].isdigit())):
                    continue
                node=self.trie
                for w in alias:
                    node=node.setdefault(w,{})
                bucket=node.setdefault(None,{})
                bucket[i]=max(bucket.get(i,0.),weight)
        self.body=[]
        self.edges=[{} for _ in docs]
        links={}
        for i,p in enumerate(docs):
            body=p.split("\n",1)[1]
            self.body.append(set(words(p)))
            for num,sent in enumerate(re.split(r"(?<=[.!?])\s+",body)):
                st=tokens(sent)
                for j,w,pos in self.match(st):
                    if i==j: continue
                    # Keep position and local context of strongest occurrence.
                    if (i,j) not in links or w>links[i,j][0]:
                        links[i,j]=(w,num,pos,set(st))
        incoming=Counter(j for i,j in links)
        self.incoming=np.array([incoming[i] for i in range(len(docs))])
        for (i,j),(w,num,pos,sentence) in links.items():
            value=w/(1+.18*num+.012*pos)
            self.edges[i][j]=(value,1,num,pos,sentence)
        for (i,j),(w,num,pos,sentence) in links.items():
            if i not in self.edges[j]:
                self.edges[j][i]=(.55*w/(1+.18*num+.012*pos),0,num,pos,sentence)
        self.degree=np.array([len(row) for row in self.edges])
        print("INDEX",self.n,"arcs",len(links),"isolates",int(sum(self.degree==0)))

    def match(self,seq):
        a=0
        while a<len(seq):
            node=self.trie
            best=None
            for b in range(a,len(seq)):
                node=node.get(seq[b])
                if node is None: break
                if None in node: best=(b,node[None])
            if best is None:
                a+=1
                continue
            b,hits=best
            if len(hits)<=40:
                for j,weight in hits.items():
                    yield j,weight*(1 if b>a else .65)/len(hits),a
            a=b+1

def pack(ids,sizes):
    t=n=0
    for rank,i in enumerate(ids[:5]):
        size=int(sizes[i,rank])
        if size+t>1024: break
        t+=size
        n+=1
    return n,t if n else 1024

def anchors(G,q,d,b):
    # Reciprocal-rank fusion plus a separate exact-title control.
    ranks=np.arange(len(d))
    x=np.empty_like(d)
    x[top(d,len(d))]=1/(8+ranks)
    y=np.zeros_like(d)
    idx=top(b,len(b))
    y[idx]=(b[idx]>0)/(8+ranks)
    rrf=4*(x+y)
    direct=np.zeros(len(d))
    for j,v,_ in G.match(tokens(q)):
        direct[j]=max(direct[j],v)
    base=rrf+.60*direct
    return rrf,direct,base

def step(G,D,q,d,base,idf):
    seed=top(base,20)
    weights={w:float(idf.get(w,0.)) for w in set(words(q))}
    scores={name:np.zeros(len(base)) for name in ("walk","weighted","residual","project")}
    for i in seed:
        if not G.edges[i]:continue
        js=np.fromiter(G.edges[i],dtype=int)
        edge=list(G.edges[i].values())
        w=np.array([e[0] for e in edge])
        deg=(1+G.degree[js])**(-.35)
        residual=weights.keys()-set(G.title[i])
        total=sum(weights[t] for t in residual)+1.e-6
        cover=np.array([sum(weights[t] for t in residual&G.body[j])/total for j in js])
        sent=np.array([sum(weights[t] for t in residual&e[4])/total for e in edge])
        sim=D[js]@D[i]
        # Correlation of the query and neighbor after projecting off the source.
        rho=(d[js]-d[i]*sim)/np.sqrt(np.maximum(1.e-5,(1-d[i]**2)*(1-sim**2)))
        prior=w*deg
        prop={"walk":np.ones(len(js)),"weighted":prior,
              "residual":prior*(.12+sent)*(.13+cover),
              "project":prior*(.12+sent)*(.13+cover)*np.exp(5*rho)}
        for name,value in prop.items():
            scores[name][js]+=base[i]*(value/value.sum())
    return scores

def discovery(G,D,q,d,b,idf):
    rrf,exact,base=anchors(G,q,d,b)
    out={"dense":top(d),"bm25":top(b),"rrf":top(rrf),"anchor":top(base)}
    for name,value in step(G,D,q,d,base,idf).items():
        for factor in (1,3):
            out[name+str(factor)]=top(base+factor*value)
    return out

def record(q,method,ids,G,sizes,dataset):
    assert len(set(ids))==len(ids)==5
    k,n=pack(ids,sizes)
    seq=" "+" ".join(tokens(q["question"]))+" "
    named=sum(any((" "+" ".join(G.title[j])+" ") in seq for j in g) for g in q["support"])
    row=dict(dataset=dataset,method=method,qid=hashlib.sha256(q["id"].encode()).hexdigest()[:16],
             hops=q["hops"],mentioned=named,tokens=n,used=k)
    for key in ("old_support_count","old_support_set","old_corpus_count","support_key","group"):
        row[key]=q.get(key,"")
    row.update(retrieval(q,ids,k))
    return row

def load():
    docs,qs,info=data()
    z=np.load("arrays/features.npz")
    assert str(z["sha"])==info["input_sha256"]
    sizes,D,Q=z["sizes"],z["D"],z["Q"]
    assert len(D)==len(docs) and len(Q)==len(qs)
    t=time.perf_counter()
    G=Mentions(docs)
    B,idf=bm(docs,[q["question"] for q in qs])
    print("INDEX_TIME",round(time.perf_counter()-t,2))
    return docs,qs,info,G,sizes,D,Q,B,idf

def report(rows,out="scores22.csv"):
    with open(out,"w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for m in sorted(set(r["method"] for r in rows)):
        sub=[r for r in rows if r["method"]==m]
        print("METRIC",rows[0]["dataset"],m,len(sub),*[round(np.mean([r[key] for r in sub])*100,3)
                 for key in ("complete","recall","complete5","mrr")],
                 "by_steps",[(h,sum(r["complete"] for r in sub if r["hops"]==h)) for h in sorted({r["hops"] for r in sub})])

if __name__=="__main__":
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    from control22 import controls
    extra=controls(docs,D,Q)
    t=time.perf_counter()
    rows=[]
    for a,q in enumerate(qs):
        out=discovery(G,D,q["question"],Q[a]@D.T,B[a],idf)
        out.update({k:v[a] for k,v in extra.items()})
        for m,ids in out.items():
            rows.append(record(q,m,ids,G,sizes,info["dataset"]))
    print("DISCOVERY_SECONDS",round(time.perf_counter()-t,2))
    report(rows)
