"""Audit transfer, label alignment, hop breakdown and the concentration of the gains."""
from stats31 import ROOT,TAGS,original,prior_e,bootstrap
from pathlib import Path
import numpy as np
import json

def audit(path):
    ar,_=original(ROOT/'results31')
    e=prior_e()
    out={}
    for pool in ['OSU','E']:
        o=out[pool]={}
        prior='hippo' if pool=='OSU' else 'shared_clique'
        sample=[];means=[]
        for j,t in enumerate(TAGS):
            z=np.load(path/f'r31_{pool}_{t}.npz')
            x=z['values'][:,list(z['names']).index('primary'),0]
            transfer=np.load(path/f'lodo31_{pool}_{t}.npz')
            assert np.array_equal(transfer['qid'],z['qid'])
            v=transfer['y'][:,0]
            if pool=="OSU":
                prev=np.array([ar[t,'hippo'][q][0] for q in z['qid']])
                dense=z['values'][:,list(z['names']).index('dense'),:4]
                ours=np.array([ar[t,'rag'][q][:4] for q in z['qid']])
                # Floating-point ties in dot products do not affect the main paired comparison.
                print('DENSE-CHECK',t,np.sum(np.any(abs(dense-ours)>1e-7,1)))
            else:
                ids={k:j for j,k in enumerate(e[t+'_qid'])}
                prev=e[t+'_y'][[ids[q] for q in z['qid']],list(e[t+'_names']).index(prior),0]
            row=o[t]=dict()
            for h in sorted(set(z['n'])):
                idx=z['n']==h
                row[str(h)]=[int(idx.sum())]+[float(w[idx].mean()) for w in (prev,v,x)]
            diff=np.column_stack([v-prev,x-v])
            b,meta=bootstrap(diff,z['g'],31232+3*int(pool=='E')+j)
            series=[float(w.mean()) for w in (prev,v,x)]
            means.append(series);sample.append(b)
            row['overall']=series
            row['intervals']=np.quantile(b,[.025,.975],axis=0).T.tolist()
            print('HELDOUT31',pool,t,series,row['intervals'])
        o['macro']={'overall':np.mean(means,0).tolist(),
            'intervals':np.quantile(np.mean(sample,0),[.025,.975],axis=0).T.tolist()}
        print('HELDOUT31',pool,'macro',o['macro'])
    return out
if __name__=="__main__":
    table=audit(ROOT/'results31')
    from emit22 import emit
    f=Path("transfer_audit31.json")
    f.write_text(json.dumps(table,separators=(',',':'))+"\n")
    emit(f)
