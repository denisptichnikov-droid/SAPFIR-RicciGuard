"""Paired one-draw comparisons on the two-group subsets of the six old banks."""
from choice30 import *
from paired22 import bootstrap

TAGS=['musique','2wikimultihopqa','hotpotqa','qasc','news','frames']
def generate(folder,out):
    from order26 import U,T,read
    from study26 import direct
    model=json.loads(gzip.decompress((ROOT/'results26'/'pair26.json.gz').read_bytes()))
    data={}
    for tag in TAGS:
        a=read(folder,tag)
        sel=a['n']==2
        a={k:z[sel] for k,z in a.items()}
        _,W=direct(model['model'],a,model['columns'])
        assert np.array_equal(T[0],E)
        d=W@U[0]/W.sum(1,keepdims=True)
        order=np.argsort(-d,kind='stable')
        d=np.take_along_axis(d,order,axis=1)
        ix=np.sort(order[:,F],axis=2)
        sz=a['sizes'][np.arange(len(d))[:,None,None],ix,np.arange(5)]
        mask=sz.cumsum(axis=2)<=1024
        gold=np.take_along_axis(a['gold'],order,axis=1)
        assert np.max(gold)<=2
        kept=np.bitwise_or.reduce(a['gold'][np.arange(len(d))[:,None,None],ix]*mask,axis=2)==3
        # A document can be an alias in some corpora. The observed group test
        # remains the same. No calibration or unique-pair claim is made.
        for key,z in dict(d=d,gold=gold,kept=kept,fit=mask.all((1,2)),g=a["component"],qid=a['qid']).items():
            data[tag+'_'+key]=z
    np.savez_compressed(out,**data)

def analyze(path):
    pack=np.load(path)
    results={}
    for i,tag in enumerate(TAGS):
        a={k[len(tag)+1:]:pack[k] for k in pack.files if k.startswith(tag+'_')}
        d=a['d'];n=len(d)
        assert np.all(np.diff(d,axis=1)<=0) and np.allclose(d.sum(1),2.)
        p=np.stack([policy(row) for row in d])
        hit=np.bitwise_or.reduce(a['gold'][:,F],axis=2)==3
        assert np.all(a["kept"]<=hit) and np.array_equal(hit[a["fit"]],a["kept"][a["fit"]])
        rows={}
        for mode,success,sel in [('five',hit,np.ones(n,bool)),('tokens',a["kept"],np.ones(n,bool)),('fit',hit,a["fit"])]:
            s=np.einsum('qij,qj->qi',p[sel],success[sel].astype(float))
            _,g=np.unique(a['g'][sel],return_inverse=True)
            sizes=np.bincount(g)
            row={'n':len(s),'quality':s.mean(0).tolist(),'largest':int(max(sizes))}
            diff=np.stack([s[:,3]-s[:,1],s[:,3]-s[:,0],s[:,3]-.9*s[:,0],s[:,3]-s[:,2]],axis=1)
            row['delta']=diff.mean(0).tolist()
            if sizes.max()<len(s)/4 and len(s)**2/(sizes@sizes)>=30:
                S=np.zeros((len(sizes),4));np.add.at(S,g,diff)
                row['CI']=np.quantile(bootstrap(S,sizes,20261231+i,5000),[.025,.975],axis=0).T.tolist()
            rows[mode]=row
            print("CORPUS",tag,mode,len(s),row['quality'])
        results[tag]=rows
    return results

if __name__=="__main__":
    if len(sys.argv)>1:
        path=Path("transfer30.npz")
        generate(Path(sys.argv[1]),path)
        tab=analyze(path)
        out=Path("outside30.json")
        out.write_text(json.dumps(tab,indent=2)+'\n')
        emit(out);emit(path)
    else:
        tab=analyze(STORE/'transfer30.npz')
        ref=json.loads((STORE/'outside30.json').read_text())
        for tag in TAGS:
            for mode,row in tab[tag].items():
                for k,v in row.items():
                    assert np.allclose(v,ref[tag][mode][k],atol=2.e-8,rtol=0),(tag,mode,k)
        print("TRANSFER30 passed")
