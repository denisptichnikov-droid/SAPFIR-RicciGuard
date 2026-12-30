"""Additional simultaneous intervals over 15 macro contrasts, not the discovery history.
Use the paired document-component bootstrap from stats31. Each family member has alpha 0.05/15.
"""
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from stats31 import ROOT, TAGS, OLD, bootstrap, original


def check():
    src=ROOT/'results31'
    with tempfile.TemporaryDirectory() as t:
        with zipfile.ZipFile(src/'answers31.zip') as ar:
            for f in ar.namelist():
                assert f==Path(f).name and f.endswith(".csv") and f.startswith("scores-")
                (Path(t)/f).write_bytes(ar.read(f))
        data,reader=original(Path(t))
        assert reader
    import stats31
    reps=100000
    columns=['complete','em','f1']
    keys=[(k,c) for k in OLD for c in columns]
    obs=[];draws=[]
    saved=stats31.REPS
    try:
        stats31.REPS=reps
        for i,tag in enumerate(TAGS):
            z=np.load(src/f'r31_OSU_{tag}.npz')
            def get(k):
                return np.array([data[tag,k][q] for q in z['qid']])[:,[0,4,5]]
            x=get('ours')
            diff=np.column_stack([x-get(m) for m in OLD])
            obs.append(diff.mean(0))
            b,_=bootstrap(diff,z['g'],41754+i)
            draws.append(b)
    finally:
        stats31.REPS=saved
    alpha=.05/len(keys)
    lower,upper=np.quantile(np.mean(draws,axis=0),[alpha/2,1-alpha/2],axis=0)
    out=dict(contrasts={},reps=reps,per_comparison_alpha=alpha,columns=['difference','lo','hi'])
    for (m,k),o,l,h in zip(keys,np.mean(obs,axis=0),lower,upper):
        out['contrasts'].setdefault(m,{})[k]=[float(o),float(l),float(h)]
        print("FAMILY31",m,k,round(o*100,4),round(l*100,4),round(h*100,4))
    return out


if __name__=="__main__":
    Path('family31.json').write_text(json.dumps(check(),sort_keys=True,indent=2)+'\n',encoding='utf-8',newline='\n')
