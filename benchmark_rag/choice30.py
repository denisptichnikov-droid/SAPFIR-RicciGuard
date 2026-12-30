"""One draw from four possible contexts. Frozen empirical stress test."""
from pathlib import Path
import numpy as np
from itertools import combinations
from scipy.optimize import linprog
import gzip,json,sys,hashlib
from emit22 import emit

ROOT=Path(__file__).parent
STORE=ROOT/'results30'
E=list(combinations(range(14),2))
F=[[0,1,2+3*i,3+3*i,4+3*i] for i in range(4)]
A=np.array([[int(v in e) for v in range(14)] for e in E],float)
B=np.array([[float(i in f and j in f) for f in F] for i,j in E])
P=np.column_stack([-B,A])

def optimize(d):
    # On a normalized degree fibre, guarantee >= one fifth of OPT
    # by comparing to the upper bound sum of the top five degrees / 2.
    tau=d[:5].sum()/10.
    if d[:5].sum()-1>=tau:
        return np.array([1.,0.,0.,0.])
    c=np.r_[-1.,-1.e-3,-1.e-6,-1.e-9,np.zeros(14)]
    res=linprog(c,A_ub=np.vstack([P,np.r_[np.zeros(4),-d]]),b_ub=np.r_[np.zeros(91),-tau],
                A_eq=np.r_[np.ones(4),np.zeros(14)][None],b_eq=[1.],
                bounds=[(0,None)]*4+[(None,None)]*14,method='highs',
                options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    assert res.success,res.message
    p=np.maximum(res.x[:4],0)
    p=p/p.sum()
    z=res.x[4:]
    # Shift all dual coordinates down so that even the largest violation disappears.
    slack=max(0.,float(np.max(A@z-B@p)))
    assert np.min(p)>=0 and abs(p.sum()-1)<1.e-12
    assert (z@d-slack)>=tau-1.e-8
    return p

def policy(d):
    mass=d[:5].sum()
    a=max(0.,mass-1)
    b=d[:2].sum()/4
    tau=mass/10
    assert b>=tau-1.e-12
    x=1. if a>=tau else float(np.clip((b-tau)/(b-a),0.,1.))
    return np.vstack([[1.,0.,0.,0.],np.ones(4)/4,
                     (1-x)*np.ones(4)/4+x*np.array([1.,0.,0.,0.]),optimize(d)])

def capture(folder):
    from science27 import load_all
    from study26 import direct
    from order26 import U,T
    a=load_all(folder)
    assert a['sizes'].max()*5<=1024
    model=json.loads(gzip.decompress((ROOT/'results26'/'pair26.json.gz').read_bytes()))
    _,W=direct(model['model'],a,model['columns'])
    assert np.array_equal(T[0],E)
    d=W@U[0]/W.sum(1,keepdims=True)
    order=np.argsort(-d,kind='stable')
    d=np.take_along_axis(d,order,axis=1)
    print("ORDER30",hashlib.sha256(order.tobytes()).hexdigest())
    gold=np.take_along_axis(a['gold'],order,axis=1)
    old=np.load(ROOT/'results27'/'study27.npz')
    assert np.array_equal(old['qid'],a['qid'])
    assert len(d)==7533 and gold.max()<=2 and np.allclose(d.sum(1),2.)
    for i,chunk in enumerate(np.array_split(d,3)):
        path=Path(f'degrees{i}.npz')
        np.savez_compressed(path,d=chunk)
        emit(path)
    np.savez_compressed("truth30.npz",gold=gold)
    emit(Path("truth30.npz"))

def calculate(path):
    d=np.concatenate([np.load(path/f'degrees{i}.npz')['d'] for i in range(3)])
    assert np.all(np.diff(d,axis=1)<=0) and np.allclose(d.sum(1),2.)
    allp=np.stack([policy(row) for row in d])
    print("POLICY30",hashlib.sha256(allp.tobytes()).hexdigest())
    gold=np.load(path/'truth30.npz')['gold']
    outcomes=np.stack([np.bitwise_or.reduce(gold[:,f],axis=1)==3 for f in F],axis=1)
    scores=(allp*outcomes[:,None,:]).sum(2)
    ref=np.load(ROOT/'results27'/'study27.npz')
    orig=ref['masks'][:,0]
    assert np.array_equal(scores[:,0],ref['x'][:,list(ref['labels']).index('B')])
    table={}
    for name,m in [('primary',orig),('strict',ref['strict']),('all',np.ones(len(d),bool))]:
        s=scores[m]
        p=allp[m]
        row={'n':len(s),'quality':s.mean(0).tolist(),'top_probability':p[:,:,0].mean(0).tolist(),
            'always_top':(p[:,:,0]>1.-1.e-8).mean(0).tolist(),
            'has_both':float((np.bitwise_or.reduce(gold[m],axis=1)==3).mean()),
            'proxy_overlap':float((d[m,:5].sum(1)>=10/9).mean())}
        if name=='primary':
            diff=np.stack([s[:,3]-s[:,1],s[:,3]-s[:,0],s[:,3]-.9*s[:,0],s[:,3]-s[:,2]],axis=1)
            rng=np.random.default_rng(20261230)
            samples=np.vstack([diff[rng.integers(len(s),size=(100,len(s)))].mean(1) for _ in range(100)])
            row['delta']=diff.mean(0).tolist()
            row['CI']=np.quantile(samples,[.025,.975],axis=0).T.tolist()
        table[name]=row
        print("TEST30",name,row)
    return table

if __name__=="__main__":
    if len(sys.argv)>1:
        capture(Path(sys.argv[1]))
        tab=calculate(Path.cwd())
        Path('metrics30.json').write_text(json.dumps(tab,indent=2)+'\n')
        emit(Path("metrics30.json"))
    else:
        tab=calculate(STORE)
        ref=json.loads((STORE/'metrics30.json').read_text())
        for name,row in tab.items():
            for k,v in row.items():
                assert np.allclose(v,ref[name][k],atol=2.e-8,rtol=0),(name,k)
        print("AUDIT30 passed")
