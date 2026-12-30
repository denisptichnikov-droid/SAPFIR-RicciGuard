"""Rebuild the public search index after independent permutations of document and query rows.
Embeddings and token lengths remain attached to their own texts. Recompute the graph and every feature.
Compare at the document level, mapping IDs back to the original order before seeing labels.
"""
from pathlib import Path
import numpy as np
from base import data
from bank31 import digest
from retrieve31 import Index
from score import retrieval
import json,time

def check():
    docs,qs,meta=data()
    tag=meta['dataset']
    saved=np.load(Path(__file__).parent/f'results31/r31_OSU_{tag}.npz')
    chunks=[dict(np.load(f'part{j}.npz')) for j in range(4)]
    assert all(str(c['sha'])==str(saved['sha'])==meta['input_sha256'] for c in chunks)
    assert all(c['first']==sum(len(b['D']) for b in chunks[:j]) for j,c in enumerate(chunks))
    D,S=[np.concatenate([c[k] for c in chunks]) for k in ('D','sizes')]
    Q,R=chunks[0]['Q'],chunks[1]['R']
    assert len(D)==len(S)==len(docs) and len(Q)==len(R)==len(qs)
    assert list(saved['qid'])==[digest(str(q['id'])) for q in qs]
    rng=np.random.default_rng(312791)
    p=rng.permutation(len(docs));q=rng.permutation(len(qs))
    t=time.perf_counter()
    idx=Index([docs[i] for i in p],D=D[p],sizes=S[p])
    u=time.perf_counter()
    rows=idx.search([qs[i]['question'] for i in q],Q[q],R[q],batch=23)
    v=time.perf_counter()
    prefix=np.array([len(idx.packed(row)) for row in rows])[np.argsort(q)]
    pred=p[np.asarray(rows)][np.argsort(q)]
    gold=saved['ids']
    assert pred.shape==gold.shape and np.all(np.diff(np.sort(pred,axis=1),axis=1)>0)
    changed=(pred!=gold).any(1)
    different=(np.sort(pred,axis=1)!=np.sort(gold,axis=1)).any(1)
    # Only now open evidence labels.
    actual=np.array([retrieval(query,row,n)['complete'] for query,row,n in zip(qs,pred,prefix)])
    prior=saved['values'][:,list(saved['names']).index('primary'),0]
    assert np.all((actual==prior)|changed)
    print('PERM31',tag,json.dumps(dict(n=len(qs),changed_rank=int(changed.sum()),
        changed_set=int(different.sum()),wins=int((actual>prior).sum()),
        losses=int((actual<prior).sum()),original=float(prior.mean()),permuted=float(actual.mean()),
        graph_seconds=u-t,query_seconds=v-u)))
if __name__=="__main__":check()
