"""Train the chosen version on historical labels and serialize numeric trees without pickle."""
import gzip
import json
from pathlib import Path
import numpy as np
from conditional22 import model,assemble
from learn22 import fit
from sets23 import train
from rank23 import columns,bank
from portable22 import infer
from export22 import export
from emit22 import emit

def main():
    a=bank("bank-dev-similar/features23.npz")
    q,i,j=a["ij"].T
    pos=a["Y"][q,i]>0
    links=assemble(a,"local")[pos]
    V=columns(a,"all")
    vertex=fit(V,a["Y"])
    link=model().fit(links,a["Y"][q[pos],j[pos]])
    n,joint=train("similar")[-1]
    assert n==38
    obj=dict(vertex=export(vertex),link=export(link),joint=export(joint))
    path=Path("musique23.json.gz")
    path.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),mtime=0))
    read=json.loads(gzip.decompress(path.read_bytes()))
    for key,m,x in [("vertex",vertex,V.reshape(-1,V.shape[-1])),("link",link,links)]:
        row=x[::3].copy(order="C")
        delta=np.max(np.abs(infer(read[key],row)-m.predict_proba(row)[:,1]))
        print("CHECK",key,len(row),delta)
        assert delta<1.e-10
    emit(path)

if __name__=="__main__":
    main()
