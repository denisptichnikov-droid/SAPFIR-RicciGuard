"""Exact conditional minimax fraction for a deterministic pair retriever.

worst_ratio is pure Python. The standalone cross-check needs SciPy and
NumPy. It uses a different optimization problem than safe31.py.
"""
from itertools import combinations
from math import fsum


def worst_ratio(d, selected):
    """Degree vector d of total mass two. Indices in selected start at 0."""
    d = tuple(float(v) for v in d)
    chosen = set(selected)
    n, k = len(d), len(chosen)
    if not (2 <= k <= n and chosen <= set(range(n))
            and abs(fsum(d)-2.) <= 1.e-10 and min(d) >= 0
            and max(d) <= 1.+1.e-12):
        raise ValueError("Invalid pair marginals or document set")
    inside = sorted((d[i] for i in chosen), reverse=True)
    outside = sorted((d[i] for i in set(range(n))-chosen), reverse=True)
    a = fsum(inside)-1.
    if a <= 0.:
        return 0.
    # In the only nontrivial case P is the complement of the output.
    F = a
    for i in range(min(n-k,k)+1):
        j = k-i
        x, y = fsum(outside[:i]), fsum(inside[:j])
        m = max(outside[:i]+inside[:j])
        other = max(outside[i:]+inside[j:],default=0.)
        F = max(F,min((x+y)/2.,x+y-m,1.-other,y,x+a))
    return a/F


def _check():
    import numpy as np
    from scipy.optimize import linprog

    rng = np.random.default_rng(20261230)
    count = solves = 0
    for n in range(4,8):
        edges = list(combinations(range(n),2))
        A = np.array([[i in e for e in edges] for i in range(n)],float)
        for k in range(2,n+1):
            w = rng.gamma(0.7,1.,size=len(edges))
            d = A @ (w/w.sum())
            sets = list(combinations(range(n), k))
            hit = np.array([[i in s and j in s for i,j in edges]+[0]
                            for s in sets],float)
            # For each ordered S,T solve min U(S)/U(T) by scaling the
            # weights by 1/U(T) and imposing unit mass on T. The last
            # column represents the common scaling factor of all degrees.
            eq = np.vstack((np.column_stack((A,-d)),hit[0]))
            rhs = np.r_[np.zeros(n),1.]
            best = 0.
            for S, row in zip(sets,hit):
                smallest = float('inf')
                for target in hit:
                    eq[-1] = target
                    result = linprog(row,A_eq=eq,b_eq=rhs,method='highs')
                    assert result.success, (n,k,S,result.message)
                    smallest = min(smallest,result.fun)
                    solves += 1
                assert abs(smallest-worst_ratio(d,S))<1.e-7, (n,k,S,smallest)
                best = max(best,smallest)
                count += 1
            top = np.argsort(-d)[:k]
            assert abs(best-worst_ratio(d,top)) < 1.e-7
    print("DETERMINISTIC31 passed", count, "sets,", solves, "fractional LPs")


if __name__ == "__main__":
    _check()
