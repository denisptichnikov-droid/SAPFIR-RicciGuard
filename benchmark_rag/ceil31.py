"""Audit deployed forward results and isolate missing supports by stage."""
from predict31 import *
from retrieve31 import DEFAULT
from itertools import permutations

def evaluate(pool,tag,m):
    a=load('bank',pool,tag)
    b={k:a[k] for k in NODE}
    z=np.load(DEFAULT.parent/f'r31_{pool}_{tag}.npz')
    picked=predict(m,b,False)['primary']
    assert np.array_equal(take(a['ids'],picked),z['ids'])
    assert np.array_equal(assess(a,picked)[0],z['values'][:,list(z['names']).index('primary')])
    order=rank(score(m['base'],a['X']))[:,:K]
    gold=a['gold']
    target=(1<<a['n'])-1
    all64=np.bitwise_or.reduce(gold,axis=1)==target
    all16=np.bitwise_or.reduce(take(gold,order),axis=1)==target
    fits=np.zeros(len(gold),bool)
    # Any order of required groups is allowed. Take the shortest alias at each position.
    for i in np.flatnonzero(all16):
        h=a['n'][i]
        lens=a['sizes'][i,order[i],:h]
        code=gold[i,order[i]]
        cost=np.stack([lens[code==(1<<j)].min(0) for j in range(h)])
        fits[i]=any(cost[list(x),np.arange(h)].sum()<=1024 for x in permutations(range(h)))
    actual=assess(a,picked)[0][:,0]
    assert np.all(actual<=fits)
    table={}
    for h in sorted(set(a['n'])):
        ix=a['n']==h
        row=[int(ix.sum())]+[int(w[ix].sum()) for w in [all64,all16,fits,actual]]
        table[int(h)]=row
        print("CEILING31",pool,tag,h,row)
    return table

if __name__=="__main__":
    m=json.loads(gzip.decompress(DEFAULT.read_bytes()))
    table={p:{t:evaluate(p,t,m) for t in TAGS} for p in ['OSU','E']}
    f=Path("ceil31.json")
    f.write_text(json.dumps(table,separators=(',',':'))+"\n")
    emit(f)
