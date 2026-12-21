"""Select up to five documents maximizing P(all relevant nodes selected).

Use the supplied Bernoulli marginals and projected pair tables on a maximum
mutual information forest of the available links. The forest assumes omitted
links are explained by tree paths or independence. Only the optimization on
this fitted distribution is exact. This model does not cover missing documents
outside the candidate pool. Apply the shared token-budget packer afterwards.

python tree22.py --self-test [--bench 3000]
"""
import numpy as np


def _forest(p, src, dst, conditional, shrink):
    n = len(p)
    graph = [[] for _ in range(n)]
    s, t = np.asarray(src, dtype=int), np.asarray(dst, dtype=int)
    q = np.asarray(conditional, dtype=float)
    if not (s.ndim == 1 and s.shape == t.shape == q.shape and 0 <= shrink <= 1):
        raise ValueError("Invalid edges or shrink")
    if not len(s):
        return graph
    if (s.min() < 0 or t.min() < 0 or s.max() >= n or t.max() >= n or
            not np.all((q >= 0) & (q <= 1))):
        raise ValueError("Invalid index or conditional")
    code = np.minimum(s,t)*n + np.maximum(s,t)
    count = np.bincount(code)
    edges = np.flatnonzero(count)
    u, v = np.divmod(edges, n)
    x = np.bincount(code, weights=p[s]*q)[edges] / count[edges]
    a, b = p[u], p[v]
    # Project onto the feasible Frechet interval before shrinking to independence.
    x = np.clip(x, np.maximum(0., a+b-1.), np.minimum(a,b))
    x = (1.-shrink)*x + shrink*a*b
    keep = (u != v) & (abs(x-a*b) > 1e-14)
    if not np.any(keep):
        return graph
    u, v, a, b, x = [z[keep] for z in (u,v,a,b,x)]
    tab = np.maximum(0., np.array([x, a-x, b-x, 1.-a-b+x]))
    null = np.array([a*b, a*(1.-b), (1.-a)*b, (1.-a)*(1.-b)])
    mi = (tab * np.log(np.maximum(tab, 1.e-300)/null)).sum(axis=0)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in np.argsort(-mi,kind="stable").tolist():
        i, j = int(u[k]), int(v[k])
        r, h = find(i), find(j)
        if r == h:
            continue
        parent[r] = h
        z = float(x[k])
        graph[i].append((j,z))
        graph[j].append((i,z))
    return graph


def _frontier(rows):
    # For equal cardinality and a fixed subtree, only the probabilities
    # conditional on the parent's two states matter. Subtrees are multiplied
    # by nonnegative sibling messages. A dominated pair can never improve.
    if len(rows) < 2:
        return rows
    rows.sort(reverse=True)
    best = -1.
    out = []
    for row in rows:
        if row[1] > best:
            out.append(row)
            best = row[1]
    return out


def _optimize(p, graph, k):
    visited = set()
    initial = [[(1.,1.,0)]]

    def combine(A,B):
        C = [[] for _ in range(min(k+1,len(A)+len(B)-1))]
        for r, aa in enumerate(A):
            for s, bb in enumerate(B[:k+1-r]):
                dest = C[r+s]
                for a,b,m in aa:
                    for c,d,l in bb:
                        dest.append((a*c,b*d,m|l))
        return [_frontier(rows) for rows in C]

    def visit(i, par, c0, c1):
        # c0 and c1 are P(Y_i=1 | parent=0 or 1). The bitmask records S.
        visited.add(i)
        F = initial
        for j,z in graph[i]:
            if j == par:
                continue
            v0 = min(1.,max(0., (p[j]-z)/(1.-p[i])))
            v1 = min(1.,max(0., z/p[i]))
            child = visit(j,i,v0,v1)
            F = child if F is initial else combine(F,child)
        out = [[] for _ in range(min(k+1,len(F)+1))]
        for r, rows in enumerate(F):
            # Omitted node is forced to zero. Included node is unrestricted.
            a,_,m = max(rows)
            out[r].append(((1-c0)*a,(1-c1)*a,m))
            if r < k:
                for a,b,m in rows:
                    out[r+1].append(((1-c0)*a+c0*b,(1-c1)*a+c1*b,m|(1<<i)))
        return [_frontier(rows) for rows in out]

    F = initial
    for i,pi in enumerate(p):
        if i not in visited:
            F = combine(F,visit(i,-1,pi,pi))
    score,_,mask = max(F[k])
    return score,mask


def choose(p,src,dst,conditional,sizes=None,shrink=0.5):
    """Return indices in decreasing marginal order. Equal document costs only."""
    p = np.asarray(p,dtype=float)
    if p.ndim != 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid marginals")
    if sizes is not None and np.unique(sizes).size > 1:
        raise ValueError("Use the common token packer after equal-count selection")
    order = np.argsort(-p,kind="stable")
    graph = _forest(p,src,dst,conditional,shrink)
    if len(p) <= 5 or not any(graph):
        return order[:5]
    score, mask = _optimize(p.tolist(),graph,5)
    if score == 0:
        return order[:5]
    return np.array([i for i in order.tolist() if mask & (1<<i)],dtype=int)


def _test():
    import itertools
    rng = np.random.default_rng(20261222)
    # Two almost interchangeable 0.4-marginal documents are jointly
    # relevant. Taking only one cannot cover the pair on positive queries.
    # Including the independent 0.38-marginal node instead makes omission
    # of the pair worth .48 rather than .60*.62=.372 at shrink=.5.
    p = np.array([1.,1.,1.,1.,.4,.4,.38])
    graph = _forest(p,[4,5],[5,4],[1.,1.],.5)
    assert abs(_optimize(p.tolist(),graph,5)[0] - .48) < 1.e-12
    assert set(choose(p,[4,5],[5,4],[1.,1.])) == {0,1,2,3,6}
    assert np.array_equal(choose(p,[],[],[]),np.arange(5))
    for n in (6,7,9):
        y = np.array(list(itertools.product([0,1],repeat=n)))
        for rep in range(12):
            s,t = np.triu_indices(n,1)
            if rep%2:
                use = rng.random(len(s)) < .18
                s,t = s[use],t[use]
            s,t = np.r_[s,t],np.r_[t,s]
            p = rng.uniform(.03,.93,n)
            top = np.argsort(-p)[:5]
            assert np.array_equal(choose(p,s,t,p[t]),top)
            assert np.array_equal(choose(p,[],[],[]),top)
            q = rng.random(len(s))
            assert np.array_equal(choose(p,s,t,q,shrink=1.),top)
            shrink = rep%3/4
            graph = _forest(p,s,t,q,shrink)
            # Independent verification by enumerating every binary labeling
            # and every five-document set via the undirected pair factorization.
            node = np.where(y,p,1-p)
            prob = node.prod(axis=1)
            for i,links in enumerate(graph):
                for j,z in links:
                    if j > i:
                        joint = np.array([[1-p[i]-p[j]+z,p[j]-z],[p[i]-z,z]])
                        prob *= joint[y[:,i],y[:,j]]/(node[:,i]*node[:,j])
            assert np.isclose(prob.sum(),1)
            assert np.allclose(prob@y,p)

            def value(ids):
                mask = np.ones(n,dtype=bool)
                mask[list(ids)] = False
                return prob[~y[:,mask].any(axis=1)].sum()

            best = max(map(value,itertools.combinations(range(n),5)))
            score,mask = _optimize(p.tolist(),graph,5)
            got = choose(p,s,t,q,shrink=shrink)
            assert len(set(got)) == 5 and np.all(np.diff(p[got]) <= 0)
            assert abs(best-score) < 1e-11 and abs(value(got)-score) < 1e-11
    print("Verified 36 exhaustive comparisons, normalization, marginals and independence.")


if __name__ == "__main__":
    import argparse
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--bench",type=int,default=0)
    args = parser.parse_args()
    if args.self_test:
        _test()
    if args.bench:
        rng = np.random.default_rng(42)
        start = time.perf_counter()
        for _ in range(args.bench):
            p = rng.beta(.5,8,64)
            a,b = np.triu_indices(64,1)
            ids = rng.choice(len(a),160,replace=False)
            s,t = np.r_[a[ids],b[ids]],np.r_[b[ids],a[ids]]
            choose(p,s,t,rng.beta(.8,6,len(s)))
        print(args.bench,"selections in",round(time.perf_counter()-start,3),"seconds")
