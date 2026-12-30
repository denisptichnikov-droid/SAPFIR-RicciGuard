"""One of four five-document contexts from 14 sorted pair marginals.

The policy requires only NumPy. Running this file also checks the proof
against independent SciPy LPs. No datasets or model weights are required.
"""
import numpy as np


def certificate(d):
    """Return a sharp deterministic test and a sufficient mixture weight.

    d must be sorted in decreasing order, nonnegative, at most one, sum two.
    For u = true mass of the top five, OPT <= max_i min(C_i, B_i + u - a).
    The value F of this envelope at a is attained on the degree fibre.
    """
    d = tuple(float(v) for v in d)
    if (len(d) != 14 or not (0 <= d[-1] <= d[0] <= 1 + 1e-12)
            or not abs(sum(d) - 2) <= 1e-10
            or any(x < y for x, y in zip(d, d[1:]))):
        raise ValueError("Expected 14 decreasing probabilities summing to two")
    total = sum(d[:5])
    a = max(0., total - 1.)
    b = (d[0] + d[1]) / 4.
    P, Q = (d[:5], d[5:]) if total <= 1. else (d[5:], d[:5])
    c = abs(total - 1.)
    pieces = []
    for i in range(6):
        j = 5 - i
        x, y = sum(P[:i]), sum(Q[:j])
        m = max(P[:i] + Q[:j])
        other = max(P[i:] + Q[j:])
        C = min((x + y) / 2., x + y - m, 1. - other)
        B = min(y, x + c)
        pieces.append((C, B))
    F = max(min(C, B) for C, B in pieces)
    deterministic = 5. * a >= F
    alpha = 1.
    if not deterministic:
        for C, B in pieces:
            for t in (0., max(0., C - B)):
                if a + t < b:
                    alpha = min(alpha, (b - min(C, B+t)/5.) / (b - (a+t)))
    return dict(a=a, b=b, F=F, alpha=max(0., alpha), pieces=pieces,
                deterministic=deterministic)


def policy(d):
    """Probabilities of {1,2} plus consecutive triples of ranks 3..14."""
    alpha = certificate(d)['alpha']
    p = np.full(4, (1. - alpha) / 4.)
    p[0] += alpha
    return p


def _check():
    from itertools import combinations
    from scipy.optimize import linprog

    rng = np.random.default_rng(20261230)
    pairs = list(combinations(range(14), 2))
    degree = np.array([[v in e for e in pairs] for v in range(14)], float)
    sets = list(combinations(range(14), 5))

    def inside(T):
        return np.array([i in T and j in T for i,j in pairs], float)

    payoffs = np.array([inside(T) for T in sets])
    options = np.array([inside((0,1,r,r+1,r+2)) for r in (2,5,8,11)])
    S = options[0]
    assert np.array_equal(S, payoffs[0])

    def solve(obj, A, rhs):
        result = linprog(obj, A_eq=A, b_eq=rhs, method="highs",
                         options={"primal_feasibility_tolerance": 1.e-9,
                                  "dual_feasibility_tolerance": 1.e-9})
        assert result.success, result.message
        return result.fun

    # Include extreme feasible fibres, a unique hub, ties, zeros, and cases
    # around D5=1 and D5=10/9. Every such vector is feasible on a complete graph.
    cases = [[1./7.]*14, [1.]+[1./13.]*13, [1.,1.]+[0.]*12,
             [.35,.2,.17,.15,.13]+[1./9.]*9,
             [.32,.24,.21,.17,.15]+[.91/9.]*9,
             [.29,.22,.21,.2,.16,.145,.14,.13,.12,.105,.1,.09,.05,.04]]
    for M in (.76,.85,.96,.999,1.,1.03,1.05,1.07,1.09,1.11,10./9.,1.12,1.3):
        cases.append([M/5.]*5+[(2.-M)/9.]*9)
        cases.append([M-4*(2.-M)/9.]+[(2.-M)/9.]*13)
    for shape in (.03,.1,.3,1.,4.):
        for _ in range(10):
            w = rng.gamma(shape, 1., size=len(pairs))
            d = degree @ (w/w.sum())
            cases.append(sorted(d, reverse=True))
    full_ids = {0, 3, 4, 5}
    n_lp = n_better = n_new_det = 0
    for case_id, values in enumerate(cases):
        d = np.array(values)
        info = certificate(d)
        p = policy(d)
        a,b,F = (info[key] for key in ('a','b','F'))
        tau = d[:5].sum()/10.
        old = 1. if a >= tau else (b-tau)/(b-a)
        assert info['alpha'] >= old - 1.e-10
        assert abs(sum(p)-1.) < 1.e-12 and min(p) >= 0
        n_better += int(info['alpha'] > old + 1.e-9)
        n_new_det += int(info['deterministic'] and old < 1.-1.e-9)

        # Solve the worst mass of the deterministic top five independently.
        assert abs(solve(S, degree, d)-a) < 1.e-8
        n_lp += 1
        # Independently solve the exact comparator at u=a for each overlap.
        # The six representatives include the largest degrees on both sides.
        exact = []
        for h in range(6):
            T = tuple(range(h))+tuple(range(5,10-h))
            val = -solve(-inside(T), np.vstack((degree,S)), np.r_[d,a])
            i = h if d[:5].sum() <= 1. else 5-h
            if abs(d[:5].sum()-1.) < 1.e-12:
                # When the two sides tie, either orientation is equivalent.
                i = h if sum(map(float,d[:5])) <= 1. else 5-h
            assert abs(val-min(info['pieces'][i])) < 1.e-8, (case_id,h,val,info)
            exact.append(val)
            n_lp += 1
        assert abs(max(exact)-F) < 1.e-8
        # An independent LP minimizes expected payoff minus one fifth
        # of each competing action. Four cases check all 2,002 competitors.
        indices = range(len(sets)) if case_id in full_ids else rng.choice(
            len(sets),size=10,replace=False)
        for i in indices:
            margin = solve(p @ options-payoffs[i]/5., degree, d)
            assert margin >= -1.e-8, (case_id, sets[i], margin, info)
            n_lp += 1
    assert n_better and n_new_det
    print("SAFE31 passed",len(cases),"fibres,",n_lp,"LPs,",
          n_better,"larger weights,",n_new_det,"additional deterministic")


if __name__ == "__main__":
    _check()
