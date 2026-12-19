import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
q, c = data(); X,_,_ = tfidf_matrix(c); Q = tfidf_matrix(c,[x[2] for x in q])[0]; S = Q@X.T
R = [sorted(range(len(c)), key=lambda d:(-round(S[i,d],12),d)) for i in range(len(q))]
for B in (2,5,10,20): print(B, sum(set(x[3]) <= set(R[i][:B]) for i,x in enumerate(q)))
first = sum(1 for i,x in enumerate(q) if R[i].index(x[3][0])<1 or R[i].index(x[3][1])<1)
print("top1 is a support:", first)
