"""Audit the archived comparisons without a model server, original datasets or GPUs."""
from pathlib import Path
import tempfile,hashlib,zipfile,shutil,json
from stats31 import analyze,ROOT,TAGS
import numpy as np

def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,(float,int)):
        assert abs(a-b)<1.e-10,(a,b)
    else:
        assert a==b,(a,b)

def main(path):
    for name,(n,h) in json.loads((path/'digests.json').read_text()).items():
        raw=(path/name).read_bytes()
        assert len(raw)==n and hashlib.sha256(raw).hexdigest()==h,name
        print("Verified",name,n)
    for pool in ['OSU','E']:
        for tag in TAGS:
            z=np.load(path/f'r31_{pool}_{tag}.npz')
            assert np.all(np.diff(np.sort(z['ids'],axis=1),axis=1)>0)
            assert np.all(z["ids"]>=0)
            if pool=="OSU":
                info=next(x for x in json.loads((ROOT/'results'/'data_summary.json').read_text()) if x['dataset']==tag)
                assert str(z['sha'])==info['input_sha256'] and np.max(z["ids"])<info['corpus']
    ref=analyze(path)
    compare(ref,json.loads((path/'stats31.json').read_text()))
    assert ref['passes']
    if (path/'answers31.zip').is_file():
        with tempfile.TemporaryDirectory() as t:
            tmp=Path(t)
            for f in path.glob('r31_*.npz'):shutil.copyfile(f,tmp/f.name)
            with zipfile.ZipFile(path/'answers31.zip') as ar:
                assert len(ar.namelist())==18
                for f in ar.namelist():
                    assert f==Path(f).name and f.endswith(".csv") and f.startswith("scores-")
                    (tmp/f).write_bytes(ar.read(f))
            full=analyze(tmp)
            assert full['reader']
            compare(full,json.loads((path/'complete31.json').read_text()))
            print("READER31 passed")
    print("REPLAY31 passed")

if __name__=="__main__":main(ROOT/'results31')
