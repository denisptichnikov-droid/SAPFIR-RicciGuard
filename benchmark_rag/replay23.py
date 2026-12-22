"""Reproduce the registered test, diagnostics and QA without downloading text or loading models."""
from pathlib import Path
import tempfile
import hashlib
import json
import numpy as np
from summary23 import summary
from answers23 import score
from audit23 import analyze
from link_stats23 import summarize
from reader_audit23 import diagnostics
from external23 import compare

def main():
    if not __debug__:raise RuntimeError("Run without -O")
    here=Path(__file__).parent/"results23"
    manifest=json.loads((here/"digests.json").read_text())
    for name,(size,h) in manifest.items():
        raw=(here/name).read_bytes()
        assert len(raw)==size and hashlib.sha256(raw).hexdigest()==h,name
    print("HASHES",len(manifest))
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)
        summary(here/"study23.npz",out)
        d=dict(np.load(here/"study23.npz"))
        score(d,here/"qa23.npz",out)
        analyze(here/"study23.npz",here,out)
        summarize(here,out)
        diagnostics(here,out)
        for tag in ("hotpotqa","2wikimultihopqa"):
            compare(here/("external_"+tag+".npz"),out)
        files=list(out.glob("*.csv"))
        assert len(files)==12
        for f in files:
            assert f.read_bytes()==(here/f.name).read_bytes(),f.name
            print("EXACT",f.name)

if __name__=="__main__":
    main()
