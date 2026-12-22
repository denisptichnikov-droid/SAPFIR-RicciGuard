"""Second retrieval from the residual question and adjacency via off-query terms."""
import argparse
import time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from route22 import words, anchors, step, top, load
from conditional22 import stem

def features_of_text(s):
    seq=[stem(x) for x in words(s)]
    yield from seq
    for a,b in zip(seq,seq[1:]):
        yield a+"_"+b

def bags(s):
    return [stem(x) for x in words(s)]

def unit(x):
    return x/(x.max(axis=-1,keepdims=True)+1.e-6)

def order(x,count=64):
    # Deterministic tie break in the shared shuffled index.
    if len(x)<=count:return top(x,count)
    v=np.partition(x,-count)[-count]
    j=np.flatnonzero(x>=v)
    return j[top(x[j],count)]

def mix(existing,slots,*rankings):
    take=list(map(int,existing))
    seen=set(take)
    for quota,ids in zip(slots,rankings):
        num=0
        for v in ids:
            if v in seen:continue
            take.append(int(v))
            seen.add(v)
            num+=1
            if num==quota:break
        assert num==quota
    assert len(take)==len(seen)==64
    return np.array(take)

class Paths:
    def __init__(self,docs,G,D):
        self.G,self.D=G,D
        n=len(docs)
        self.vectorizer=CountVectorizer(analyzer=features_of_text,binary=False,dtype=np.float32,
                                        min_df=2,max_df=.4)
        X=self.vectorizer.fit_transform(docs)
        vocab=self.vectorizer.get_feature_names_out()
        pair=np.array(["_" in w for w in vocab])
        self.pair=pair
        length=np.asarray(X.sum(axis=1)).ravel()
        df=np.asarray((X>0).sum(axis=0)).ravel()
        idf=np.log((n+1)/(df+.5))
        self.idf=idf
        # The PRF branch uses the unigrams with largest IDF-adjusted term frequency.
        freq=X.copy()
        freq.data=np.log1p(freq.data)*idf[freq.indices]*(~pair[freq.indices])
        self.freq=freq
        den=1.2*(.25+.75*length/max(1,length.mean()))
        X.data=2.2*X.data/(X.data+np.repeat(den,np.diff(X.indptr)))
        self.lookup=X.T.tocsr()
        T=self.vectorizer.transform([s.split("\n",1)[0] for s in docs])
        T.data[:]=1.
        self.titles=T
        X.data[:]=1.
        self.trans=X.T.tocsr()
        self.occ=X
        # A document can point to another through a rare third term or phrase.
        H=(X+.75*T).tocsr()
        H.data*=((df[H.indices]<=max(20,n*.025))*idf[H.indices]**1.5*
                 np.where(pair[H.indices],1.3,1.)).astype(np.float32)
        H.eliminate_zeros()
        self.H=H
        self.inv=(X+1.5*T).T.tocsr()
        self.n=n

    def search(self,q,d,b,idf,wrong=None,trace=None):
        G,D=self.G,self.D
        _,_,base=anchors(G,q,d,b)
        s=step(G,D,q,d,base,idf)
        z=base+.5*(s["weighted"]+s["residual"])
        second=np.zeros(len(d))
        for i in order(z,20):
            if not G.edges[i]:continue
            j=np.fromiter(G.edges[i],dtype=int)
            w=np.array([v[0] for v in G.edges[i].values()])*(1+G.degree[j])**(-.35)
            second[j]+=z[i]*w/w.sum()
        initial=[base,*[base+s[m] for m in ("weighted","residual","project")],d,b]
        original=np.array(list(dict.fromkeys([int(j) for x in initial for j in order(x,5)]+
                          order(z+.35*second).tolist()))[:64])
        core=original[:32]
        seeds=order(z,8) if wrong is None else wrong
        strength=(.25+.75*unit(z[seeds])).astype(np.float32) if wrong is None else np.ones(8,np.float32)
        dense=D[seeds]@D.T
        qi=self.vectorizer.transform([q]).indices
        weights=self.idf[qi]*np.where(self.pair[qi],.55,1.)
        w=weights/(weights.sum()+1.e-6)
        hit=self.occ[seeds][:,qi].toarray()
        impact=self.lookup[qi].toarray()
        covers=self.trans[qi].toarray()
        left=hit@w
        residual=(1-hit)*w
        right=residual@covers
        # New lexical score, and the sum of unique shares supplied by both ends.
        rbm=residual@impact
        both=right+left[:,None]
        common=(hit*w)@covers
        exclusive=np.sqrt(np.maximum(0,(left[:,None]-common)*right))
        qbm=w@impact
        # Explicit feedback controls. Fixed top 20 feedback terms.
        fb=self.freq[seeds]
        tf=np.asarray(fb.T@strength).ravel()
        ids=order(tf,20)
        prf=tf[ids]@self.lookup[ids]
        prf=.55*unit(qbm)+.45*unit(np.asarray(prf))
        dc=.65*d+.35*(strength@dense)/strength.sum()
        # Aggregate evidential paths while discounting shared words of the question.
        h=self.H[seeds].copy()
        h.data[np.isin(h.indices,qi)]=0.
        strength=strength[:,None]
        affinity=(h@self.inv).toarray()
        similarity=np.maximum(0,dense)
        direct=np.zeros_like(dense)
        for k,i in enumerate(seeds):
            for j,e in G.edges[i].items():
                direct[k,j]=e[0]
        ii=np.arange(len(seeds))
        affinity[ii,seeds]=0
        similarity[ii,seeds]=0
        sem=similarity**1.5
        hidden=1.-np.exp(-affinity/32.)
        edge=.65*hidden+.35*sem
        residual_dense=(d[None,:]-d[seeds,None]*dense)/np.sqrt(np.maximum(
                           1.e-5,(1-d[seeds,None]**2)*(1-dense**2)))
        clipped=np.clip(residual_dense,0.,1.)
        connection=1-(1-edge)*(1-direct)
        lex=unit(rbm)
        remaining=.55*lex+.45*clipped
        rho=strength*(.1+remaining)*(.1+exclusive)*(.06+connection)
        residual_score=(strength*remaining).max(0)
        bridged=rho.max(0)
        raw_score=(strength*edge*(.08+np.maximum(d,0))).max(0)
        purely_dense=(strength*sem*(.08+np.maximum(d,0))).max(0)
        pure_terms=(strength*hidden*(.08+np.maximum(d,0))).max(0)
        prf_rank=order(.5*unit(dc)+.5*prf)
        residual_rank=order(residual_score)
        link_rank=order(bridged)
        raw_rank=order(raw_score)
        dense_rank=order(d)
        bm_rank=order(b)
        plain=original[32:]
        pools={"old":original,
               "dense":mix(core,[16,16],dense_rank,bm_rank),
               "feedback":mix(core,[16,16],plain,prf_rank),
               "residual":mix(core,[16,16],plain,residual_rank),
               "semantic":mix(core,[16,16],plain,order(purely_dense)),
               "words":mix(core,[16,16],plain,order(pure_terms)),
               "similar32":mix(core,[32],raw_rank),
               "similar":mix(core,[16,16],plain,raw_rank),
               "bridge":mix(core,[16,16],plain,link_rank),
               "bridge32":mix(core,[32],link_rank),
               "fusion":mix(core,[8,8,16],plain,residual_rank,link_rank)}
        # Inputs of all contesting models are computed before any relevance checks.
        def describe(j):
            node=[qbm[j],w@covers[:,j],(weights[:,None]*covers[:,j]).sum(0),
                  prf[j],dc[j],residual_score[j],raw_score[j],bridged[j]]
            extras=[]
            for x in (similarity,hidden,direct,right,common,both,exclusive,clipped,lex,remaining,
                      hidden*remaining,hidden*exclusive,sem*exclusive,sem*remaining,direct*remaining,rho):
                v=strength*x[:,j]
                extras.extend([v.max(0),v.sum(0),v[0]])
            return np.column_stack(node+extras).astype(np.float32)
        if trace is not None:
            # Log the contributing source for each of the 16 replacements, not the label.
            sim=strength*sem
            for key,score in (("similar",strength*edge),("words",strength*hidden),
                              ("semantic",sim),("bridge",rho)):
                dest=pools[key][-16:]
                src=seeds[score[:,dest].argmax(0)]
                src=np.where(score[:,dest].max(0)>0,src,-1)
                trace[key]=np.column_stack([dest,src,seeds[sim[:,dest].argmax(0)]])
        return pools,describe,seeds

def run():
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    t=time.perf_counter()
    idx=Paths(docs,G,D)
    print("LEXICAL_INDEX",idx.H.shape,idx.H.nnz,time.perf_counter()-t)
    output=[]
    for a,q in enumerate(qs):
        pools,describe,seeds=idx.search(q["question"],Q[a]@D.T,B[a],idf)
        output.append(pools)
    print("SEARCH_SECONDS",time.perf_counter()-t)
    for m in output[0]:
        n=0
        recalls=[]
        for p,q in zip(output,qs):
            covered=[bool(set(p[m]).intersection(g)) for g in q["support"]]
            n+=int(all(covered))
            recalls.append(np.mean(covered))
        print("POOL",m,n,len(qs),round(n/len(qs),6),round(np.mean(recalls),6))

if __name__=="__main__":
    run()
