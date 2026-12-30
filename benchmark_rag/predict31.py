"""Budget-aware search over all C(16,5) alternatives. Only whole documents count."""
from graph31 import *

def components(m,A):
    p=score(m['base'],A['X'])
    seq,node,pair=graph(A,p)
    v=score(m['node'],node)
    w=score(m['pair'],pair)
    v=.75*v+.25*take(p,seq)
    v/=v.sum(1,keepdims=True)
    w/=w.sum(1,keepdims=True)
    adj=np.zeros((len(w),K,K))
    adj[:,I,J]=w
    adj[:,J,I]=w
    priority=.5*v+.25*adj.sum(2)
    order=rank(priority)
    seq=take(seq,order)
    v=take(v,order)
    adj=adj[np.arange(len(v))[:,None,None],order[:,:,None],order[:,None,:]]
    return seq,v,adj,p

def forward(m,A,controls=True):
    seq,v,adj,p=components(m,A)
    sizes=take(A['sizes'],seq)
    # Optimize the value visible within the exact 1024-token prefix.
    sz=sizes[:,F,np.arange(5)]
    mask=sz.cumsum(axis=2)<=1024
    vertices=(v[:,F]*mask).sum(2)
    pairs=(adj[:,F[:,L],F[:,R]]*mask[:,:,R]).sum(2)
    def pick(value):
        return take(seq,F[value.argmax(1)])
    out={'primary':pick(.45*vertices+.55*pairs)}
    if controls:
        out.update(node=rank(score(m['local'],local(A['X'])))[:,:5],
                   base=rank(p)[:,:5], graphnode=pick(vertices),pairs=pick(pairs),
                   degree=seq[:,:5],raw=pick(.45*v[:,F].sum(2)+.55*adj[:,F[:,L],F[:,R]].sum(2)))
    return out

def predict(m,A,controls=True):
    rows=[forward(m,crop(A,slice(i,i+32)),controls) for i in range(0,len(A['X']),32)]
    return {k:np.concatenate([z[k] for z in rows]) for k in rows[0]}

def assess(A,rows):
    hits=take(A['gold'],rows)
    sz=take(A['sizes'],rows)[:,np.arange(5),np.arange(5)]
    mask=sz.cumsum(1)<=1024
    def result(h):
        counts=np.array([int(k).bit_count() for k in np.bitwise_or.reduce(h,axis=1)])
        return [counts==A['n'],counts/A['n']]
    return np.column_stack(result(hits*mask)+result(hits)),(sz*mask).sum(1)

def run(pool,tag):
    a=load('bank',pool,tag)
    train=np.load("training31.npz")
    assert set(train['qid']).isdisjoint(a['qid'])
    assert set(train['qid2']).isdisjoint(a['qid2'])
    model=json.loads(gzip.decompress(Path('model31.json.gz').read_bytes()))
    b={k:a[k] for k in NODE}
    start=time.perf_counter()
    out=predict(model,b)
    elapsed=time.perf_counter()-start
    assert np.array_equal(out['primary'][:4],predict(model,crop(b,slice(0,4)),False)['primary'])
    ids=take(a['ids'],out['primary'])
    assert all(len(set(row))==5 for row in ids)
    print("LOCK31",pool,tag,hashlib.sha256(ids.tobytes()).hexdigest(),a['times'],elapsed)
    if pool=="OSU":
        Path("ranks").mkdir(exist_ok=True)
        Path(f"ranks/{tag}.json").write_text(json.dumps(dict(method='ours',data=str(a['sha']),
            start=0,ids=ids.tolist(),stats=dict(n=len(ids)))))
    sup=set(train['sup'])
    seen=[not sup.isdisjoint(u.split()) for u in a['sup']]
    metrics={k:assess(a,row) for k,row in out.items()}
    for j,k in enumerate(['dense','bm25','anchor']):
        metrics[k]=(a['base'][:,j],np.full(len(ids),-1))
    path=Path(f"r31_{pool}_{tag}.npz")
    np.savez_compressed(path,**{k:a[k] for k in ['qid','g','sup','n','sha','times']},
        seen=seen,names=list(metrics),values=np.stack([m[0] for m in metrics.values()],1),
        cost=np.stack([m[1] for m in metrics.values()],1),elapsed=elapsed,ids=ids.astype('i'))
    emit(path)
if __name__=="__main__":
    for pool in ['OSU','E']:
        for tag in TAGS:
            run(pool,tag)
