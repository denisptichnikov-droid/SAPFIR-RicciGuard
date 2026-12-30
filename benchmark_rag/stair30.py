"""Independent finite tests of the mixed layer and the scaling curve.

Only the mixed layer in Lemma 4 is played here. A row is a t-subset of
A. Its adversary can place unit mass on ANY one d-subset of B. The payoff
is the sum over rows of the minimum coverage probability over B choices.
There is no hidden clique, no completion to common marginals in this
auxiliary game. It is not the full finite-n game of Theorem 1.
"""
from fractions import Fraction as F
from itertools import combinations as sets, combinations_with_replacement as reps
from math import comb as C


def three(a, b, t, d, k):
    # All actions with a nonempty rectangular incidence matrix. Flatten
    # row by row with a zero guard bit after each row. Adding 'ones'
    # sets that guard iff every column in the row is one.
    rows = list(sets(range(a), t))
    cols = list(sets(range(b), d))
    w = len(cols)
    ones = sum(1 << (i*(w+1)) for i in range(len(rows)))
    guards = ones << w

    def full(x):
        return ((x + ones) & guards).bit_count()

    actions, first = [], []
    for i in range(max(t,k-b), min(k-d,a)+1):
        first.append(len(actions))
        left = [sum(1 << (j*(w+1)) for j, r in enumerate(rows)
                    if set(r).issubset(x)) for x in sets(range(a),i)]
        right = [sum(1 << j for j, c in enumerate(cols)
                     if set(c).issubset(y)) for y in sets(range(b),k-i)]
        actions.extend(x*y for x in left for y in right)
    # Minima are piecewise linear in the three probabilities. Break lines
    # inside the simplex have p_i=p_j or p_i=1/2 (equality of subset sums).
    # All possible vertices up to permutation have weights proportional to
    # (1,0,0), (1,1,0), (1,1,1) or (2,1,1). Equalities on the boundary give
    # only the endpoints and the midpoint. Evaluate by level sets, exactly.
    v1 = v2 = v3 = count = 0
    for i in first:  # permuting A,B separately fixes the first action
        x = actions[i]
        v1 = max(v1, 12*full(x))
        for y in actions:
            v2 = max(v2, 6*(full(x|y)+full(x&y)))
        for y,z in reps(actions,2):
            count += 1
            base = full(x|y|z)+full(x&y&z)
            v3 = max(v3, 4*(base+full((x&y)|(x&z)|(y&z))))
            # The first action is the heavy one for the (2,1,1) case.
            v3 = max(v3, 3*(base+full(x|(y&z))+full(x&(y|z))))
    return [F(v,12) for v in (v1,max(v1,v2),max(v1,v2,v3))], count


def check():
    games = tests = triples = sharp = positive = 0
    for t,d in [(1,1),(2,1),(3,1),(1,2),(2,2),(3,2),(2,3)]:
        for a in range(t+1,t+4):
            for b in range(d+1,d+5):
                for k in range(t+d, min(a+b, t+b+1)):
                    if C(a+b,k)>650:
                        continue
                    v,n = three(a,b,t,d,k)
                    triples += n
                    games += 1
                    w = C(b,d)
                    for s,x in enumerate(v,1):
                        tests += 1
                        # Count incidences. Small cores are capped by M_u,
                        # larger ones cannot cover all active rows if their
                        # completion capacity is less than w/s.
                        eligible = [(C(i,t),C(k-i,d),k-i) for i in
                                    range(max(t,k-b),min(k-d,a)+1)
                                    if s*C(k-i,d)>=w]
                        upper = max([F(m*h,w) for m,h,q in eligible]+[F(0)])
                        # Lower certificates from trivial exact covers only.
                        lower = max([F(m*h,w) for m,h,q in eligible if
                                     q==d or q==b or (d==1 and b%q==0)]+[F(0)])
                        assert lower <= x <= upper, (a,b,t,d,k,s,x,lower,upper)
                        positive += int(x>0)
                        sharp += int(x==upper and x>0)
    print("MIXED",games,tests,triples,positive,sharp)


def curve():
    # Compare finite combinatorial constants with the limiting curve.
    # This computation tests constants only, not the asymptotic remainder.
    for k in [32,128,512,2048]:
        errors=[]
        for r in range(2,9):
            for t in range(1,r):
                d = r-t
                peak = t/r
                top = peak**t*(1-peak)**d
                pairs = [(C(k-i,d),C(i,t)*C(k-i,d)) for i in range(t,k-d+1)]
                M = max(v for h,v in pairs)
                assert M==pairs[(t*(k+1)-1)//r-t][1]
                for step in range(8,161):
                    theta=step/10
                    z=min(peak,max(0,1-theta**(-1/d)))
                    val=z**t*(1-z)**d/top
                    # Right-continuous convention in the staircase diagram.
                    level = max([v for h,v in pairs if step*h>=10*C(k,d)]+[0])/M
                    errors.append(abs(val-level))
        print("CURVE",k,len(errors),max(errors),sum(errors)/len(errors))
        if k==2048:
            assert max(errors)<.04


if __name__=="__main__":
    check()
    curve()
