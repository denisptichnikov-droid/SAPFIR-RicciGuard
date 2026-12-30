"""Descriptive post-hoc check: exact answers with every labelled support group present."""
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
    out={}; estimates=[]; samples=[]
    methods=('ours',)+OLD
    for i,tag in enumerate(TAGS):
        with np.load(src/f'r31_OSU_{tag}.npz') as z:
            score=np.array([[data[tag,k][q] for k in methods] for q in z['qid']])
            g=z['g']
        c,em,f1=score[:,:,0],score[:,:,4],score[:,:,5]
        assert np.isin(c,[0,1]).all() and np.isin(em,[0,1]).all()
        joint=c*em
        sub={}
        for a,b in [(1,0),(0,1),(1,1),(0,0)]:
            ix=(c[:,0]==a)&(c[:,1]==b)
            sub[str(a)+str(b)]=[int(ix.sum()),int(em[ix,0].sum()),int(em[ix,1].sum()),
                float((f1[ix,0]-f1[ix,1]).sum()/len(g))]
        assert np.isclose(sum(row[3] for row in sub.values()),(f1[:,0]-f1[:,1]).mean())
        estimates.append(joint.mean(0))
        draws,_=bootstrap(joint[:,:1]-joint[:,1:],g,31731+i)
        samples.append(draws)
        out[tag]=dict(subgroups=sub,complete=int(c[:,0].sum()),complete_and_em=int(joint[:,0].sum()))
    for t,mean,b in zip(TAGS+('macro',),estimates+[np.mean(estimates,0)],samples+[np.mean(samples,0)]):
        row=out.setdefault(t,{})
        row['joint']=dict(zip(methods,mean.tolist()))
        row['interval_against']=dict(zip(OLD,np.quantile(b,[.025,.975],axis=0).T.tolist()))
        print("JOINT31",t,row)
    out['columns']=['count','ours_exact','hippo_exact','contribution_to_F1_difference']
    out['subgroup_key']='presence of all whole support groups, ours then hippo'
    return out


if __name__=="__main__":
    Path('joint31.json').write_text(json.dumps(check(),sort_keys=True,indent=2)+'\n',encoding='utf-8',newline='\n')
