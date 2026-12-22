"""Cross-check exported retrieval vs the independent benchmark path, without downloads."""
import numpy as np
from bank26 import make
from pair26 import Index,direct
rng=np.random.default_rng(20261222)
def normal(n):
    z=rng.normal(size=(n,384)).astype(np.float32)
    return z/np.linalg.norm(z,axis=1)[:,None]

for with_titles in (False,True):
    docs=[(f"Alpha {j}" if with_titles else "")+
        f"\nSome sources {j} discuss Alpha {(j+1)%111} and station {j%10} of Astro {j%15}."
        for j in range(111)]
    qs=[f"Which station {j%10} lists Alpha {j}?" for j in range(37)]
    D=normal(len(docs));Q=normal(len(qs));R=normal(len(qs))
    for size in (45,350):
        sizes=rng.integers(10,size,size=(len(D),5),dtype=np.int32)
        idx=Index(docs,D=D,sizes=sizes)
        bank,c=make(docs,qs,D,Q,R,sizes)
        expected,_=direct(idx.pair["model"],bank,idx.pair["columns"])
        expected=np.take_along_axis(c,expected,axis=1)
        for batch in (5,32):
            rows=idx.search(qs,Q,R,batch=batch)
            assert np.array_equal(rows,expected)
            assert all(len(set(row))==5 and len(idx.packed(row))<=5 for row in rows)
            print("PAIR_OK",with_titles,size,batch,len(rows))
