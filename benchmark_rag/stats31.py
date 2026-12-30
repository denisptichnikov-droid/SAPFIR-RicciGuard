"""Paired comparisons for Protocol 31. Python 3.11 and numpy only.
Run python benchmark_rag/stats31.py scores with all six retrieval files.
Optional reader CSVs must cover all OSU questions exactly once.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parent
TAGS = ('musique', '2wikimultihopqa', 'hotpotqa')
OLD = ('hippo', 'knn', 'rag', 'linear', 'hybrid')
OLD_E = ('shared_clique', 'chain')
RETR = ('complete', 'recall', 'complete5', 'recall5')
QA = ('em', 'f1')
REPS = 10000
SEED = 20263101


def file_hash(b):
    return hashlib.sha256(b).hexdigest()


def read_csv(b):
    return csv.DictReader(io.StringIO(b.decode('utf-8-sig'), newline=''))


def original(folder):
    """Align score rows by actual archived question ID. No sorting by method."""
    records = {}
    identities = {}

    def add(row, extra=False):
        tag, m = row['dataset'], row['method']
        assert tag in TAGS
        if extra:
            assert m == 'ours'
        elif m not in OLD:
            return
        i, n, q = int(row['idx']), int(row['n']), row['qid'].strip()
        assert 0 <= i < n and q and int(row['hops']) >= 1
        ident = (q, n, int(row['hops']))
        assert identities.setdefault((tag, i), ident) == ident
        group = records.setdefault((tag,m), {})
        assert q not in group
        scores = [float(row[k]) for k in RETR+QA]
        tokens = int(row['context_tokens'])
        assert all(0 <= x <= 1 for x in scores)
        assert 0 <= tokens <= 1024 and 0 <= int(row['used']) <= 5
        assert int(row['truncated']) in (0,1)
        group[q] = scores + [tokens]

    path = ROOT/'results'
    with zipfile.ZipFile(path/'paired_scores.zip') as ar:
        manifest = list(read_csv((path/'shards.csv').read_bytes()))
        assert len(manifest) == len(set(r['file'] for r in manifest)) == 48
        for r in manifest:
            b = ar.read(r['file'])
            assert file_hash(b) == r['sha256']
            for row in read_csv(b):
                add(row)
    files = sorted(folder.rglob('scores-*-ours-*.csv'))
    for f in files:
        for row in read_csv(f.read_bytes()):
            add(row,True)
    return records, bool(files)


def prior_e():
    path = ROOT/'results26'
    b = (path/'study26.npz').read_bytes()
    assert [len(b),file_hash(b)] == json.loads((path/'digests.json').read_text())['study26.npz']
    with np.load(io.BytesIO(b)) as z:
        return {k:z[k] for k in z.files if k.endswith(('_names','_qid','_n','_y'))}


def merge(pool, tag, z, prev, reader):
    q = list(z['qid'].astype(str))
    n = len(q)
    assert n == len(set(q)) and all(len(x)==16 for x in q)
    m = list(z['names'].astype(str))
    assert len(m)==len(set(m)) and 'primary' in m
    old = OLD if pool == 'OSU' else OLD_E
    names = [('new_'+k if k in old else k) for k in m]
    assert len(set(names))==len(names)
    x = z['values'].astype(float)
    cost = z['cost'].astype(float)
    assert x.shape==(n,len(m),4) and cost.shape==(n,len(m))
    assert np.all((cost == -1) | ((cost>=0)&(cost<=1024)))
    assert np.all(x[:,:,:2] <= x[:,:,2:]+1.e-7)
    values = {k:x[:,i] for i,k in enumerate(names)}
    budget = {k:cost[:,i] for i,k in enumerate(names)}
    if pool == 'OSU':
        for k in OLD + (('ours',) if reader else ()):
            rows = prev[tag,k]
            assert set(rows) == set(q), (tag,k,len(rows),n)
            v = np.array([rows[i] for i in q])
            if k == 'ours':
                np.testing.assert_allclose(v[:,:4],values['primary'],atol=1.e-7,rtol=0.)
                values['primary'] = v[:,:6]
                # For a first truncated document, the reader charges 1024 tokens.
                # An archive reporting whole documents alone may charge zero.
                a=budget['primary']
                assert np.all((a==v[:,6]) | (a<0) | ((a==0)&(v[:,6]==1024)))
                budget['primary'] = v[:,6]
            else:
                values[k] = v[:,:6] if reader else v[:,:4]
                budget[k] = v[:,6]
    else:
        ii = {str(h):i for i,h in enumerate(prev[tag+'_qid'])}
        assert len(ii)==len(prev[tag+'_qid']) and set(ii)==set(q)
        idx = [ii[h] for h in q]
        if z['n'].shape == (n,):
            assert np.array_equal(prev[tag+'_n'][idx], z['n'])
        for k in OLD_E:
            j = list(prev[tag+'_names']).index(k)
            values[k] = prev[tag+'_y'][idx,j,:]
    for k,v in values.items():
        assert np.isfinite(v).all() and (v>=0).all() and (v<=1).all()
        assert np.all(v[:,0]<=v[:,1]+1.e-7)
    return values, budget


def bootstrap(diff, g, seed):
    """Resample components, then recompute question-weighted paired differences."""
    _, ix = np.unique(g, return_inverse=True)
    sizes = np.bincount(ix)
    ng = len(sizes)
    total = np.zeros((ng,diff.shape[1]))
    np.add.at(total,ix,diff)
    rng = np.random.default_rng(seed)
    out = np.empty((REPS,diff.shape[1]))
    # A matrix of component multiplicities avoids a batch x questions x methods tensor.
    for i in range(0,REPS,128):
        b = min(REPS-i,128)
        ids = rng.integers(ng,size=(b,ng))
        ids += np.arange(b)[:,None]*ng
        copies = np.bincount(ids.ravel(),minlength=b*ng).reshape(b,ng).astype(float)
        out[i:i+b] = (copies@total)/(copies@sizes)[:,None]
    return out, dict(groups=ng, largest=int(sizes.max()),
                     effective=float(len(ix)**2/(sizes@sizes)))


def analyze(folder):
    scores, reader = original(folder)
    e = prior_e()
    result = dict(reps=REPS,seed=SEED,reader=reader,scale='proportion',
                  intervals='primary minus named method, percentile 95%, paired by component',
                  wins='counts across questions, summed across corpora in macro rows')
    for pool,prev in [('OSU',scores),('E',e)]:
        out = result[pool] = {}
        ref = 'hippo' if pool=='OSU' else 'shared_clique'
        summaries, draws = [], []
        for j,tag in enumerate(TAGS):
            files = list(folder.rglob('r31_'+pool+'_'+tag+'.npz'))
            assert len(files)==1, (pool,tag,files)
            with np.load(files[0], allow_pickle=False) as z:
                values,budgets = merge(pool,tag,z,prev,reader)
                seen, g, sup = z['seen'].astype(bool), z['g'], z['sup'].astype(str)
            n = len(values['primary'])
            assert seen.shape==g.shape==sup.shape==(n,)
            labels = {}
            for line,group in zip(sup,g):
                for doc in line.split():
                    assert labels.setdefault(doc,group)==group
            means, costs, excl = {}, {}, {}
            keys = []
            for name in sorted(values):
                v = values[name]
                cols = (RETR+QA)[:v.shape[1]]
                means[name] = {k:float(v[:,i].mean()) for i,k in enumerate(cols)}
                if (~seen).any():
                    excl[name] = {k:float(v[~seen,i].mean()) for i,k in enumerate(cols)}
                if name in budgets and (budgets[name]>=0).all():
                    costs[name] = float(budgets[name].mean())
                if name != 'primary':
                    keys.extend((name,k,i) for i,k in enumerate(cols))
            if j==0:
                order=keys
            assert keys==order
            dif = np.column_stack([values['primary'][:,i]-values[name][:,i] for name,k,i in keys])
            b,meta = bootstrap(dif,g,SEED+3*int(pool=='E')+j)
            draws.append(b)
            summaries.append((dif.mean(0), (dif>1.e-9).sum(0), (dif< -1.e-9).sum(0)))
            out[tag] = dict(n=n,**meta,mean=means,tokens=costs,
                            disjoint_n=int((~seen).sum()), disjoint=excl)
        runs = [out[tag] for tag in TAGS]
        macro = out['macro'] = dict(n=sum(x['n'] for x in runs),
                                    disjoint_n=sum(x['disjoint_n'] for x in runs))
        assert macro['n']==(2915 if pool=='OSU' else 4111)
        for label in ('mean','disjoint'):
            macro[label] = {m:{k:float(np.mean([x[label][m][k] for x in runs])) for k in runs[0][label][m]}
                            for m in runs[0][label] if all(m in x[label] for x in runs)}
        macro['tokens'] = {m:float(np.mean([x['tokens'][m] for x in runs]))
                           for m in runs[0]['tokens'] if all(m in x['tokens'] for x in runs)}
        draws.append(np.mean(draws,axis=0))
        summaries.append(tuple((np.mean if i==0 else np.sum)(a,axis=0)
                               for i,a in enumerate(zip(*summaries))))
        for tag,b,(d,w,l) in zip(TAGS+('macro',),draws,summaries):
            row = out[tag]
            q = np.quantile(b,[.025,.975],axis=0)
            contrasts = row['vs'] = {}
            for i,(name,k,_) in enumerate(keys):
                contrasts.setdefault(name,{})[k] = dict(delta=float(d[i]),lo=float(q[0,i]),
                    hi=float(q[1,i]),wins=int(w[i]),losses=int(l[i]))
            print('MEAN31',pool,tag,row['n'],row['disjoint_n'],
                  {m:round(100*v['complete'],3) for m,v in row['mean'].items()})
            print('PAIRED31',pool,tag,ref,contrasts[ref]['complete'])
            if pool=='OSU' and reader:
                print('QA31',tag,row['mean']['primary']['f1'],contrasts[ref]['f1'])
        if pool=='OSU':
            result['passes'] = bool(macro['vs'][ref]['complete']['lo']>0 and
                all(x['vs'][ref]['complete']['lo']>-.02 for x in runs))
            print('PROTOCOL31',result['passes'])
    return result


if __name__=='__main__':
    report=analyze(Path(sys.argv[1]))
    Path('stats31.json').write_text(json.dumps(report,ensure_ascii=True,allow_nan=False,
                                    sort_keys=True,separators=(',',':'))+'\n',encoding='utf-8')

    from emit22 import emit
    emit(Path("stats31.json"))
