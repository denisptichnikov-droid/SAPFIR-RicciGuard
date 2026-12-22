"""Check conditional expectations by enumerating every within-stratum permutation."""
import numpy as np
from itertools import product,permutations
from summary25 import stratified_expected
g=np.array([1,0,1,0,1,0])
y0=np.array([0,1,1,1,0,1])
y1=np.array([1,1,1,0,0,0])
z=np.array([0,0,0,1,1,2])
for m in [np.ones(6,int),np.array([2,0,1,0,0,4]),np.array([0,0,1,2,1,1])]:
    groups=[list(permutations(np.repeat(g[z==i],m[z==i]))) for i in range(3)]
    p=[np.where(np.concatenate([a,b,c]),np.repeat(y0,m),np.repeat(y1,m)).mean()
       for a,b,c in product(*groups)]
    assert np.isclose(np.mean(p),stratified_expected(m,z,g,y0,y1))
print("Exhaustive stratified mixture checks passed")
