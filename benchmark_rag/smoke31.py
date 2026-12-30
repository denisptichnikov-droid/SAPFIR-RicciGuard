"""Exercise the actual exported trees and CLI index without fetching external models."""
import numpy as np
from retrieve31 import Index
from guard31 import choices
from predict31 import predict

rng=np.random.default_rng(31233)
def unit(n):
    x=rng.normal(size=(n,384)).astype('f')
    return x/np.linalg.norm(x,axis=1,keepdims=True)
docs=[f"Author {i}\nAuthor {(i+1)%96} wrote Volume {i%13} in City {(i+7)%21}. Series {i%17}." for i in range(96)]
questions=['Where did Author 3 write Volume 8?', 'Who wrote Series 3?', 'Which volume mentions City 9?']
D,Q,R=map(unit,[len(docs),len(questions),len(questions)])
idx=Index(docs,D=D,sizes=np.full((96,5),120))
a=idx.search(questions,Q,R)
assert a==idx.search(questions,Q,R,batch=1)
assert a==idx.search(questions,Q,R,controls=True)['primary']
assert all(len(set(ids))==5 and len(idx.packed(ids))==5 for ids in a)
b=idx.safe_search(questions,Q,R,seed=10)
assert b==idx.safe_search(questions,Q,R,batch=1,seed=10)
assert all(len(set(ids))==5 and code in [1,2,3] for ids,code in b)
# Replace labels that are not model inputs. The primary ranking must be identical.
test=idx.engine.create(questions,Q,R)
baseline=predict(idx.model,test,False)['primary']
test.update(gold=np.ones((len(questions),64)),n=np.ones(len(questions))*42)
assert np.array_equal(baseline,predict(idx.model,test,False)['primary'])
print("SMOKE31 passed")
