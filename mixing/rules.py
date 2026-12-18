"""Time selectors. Input is a connected, unweighted simple graph only."""
import math

import networkx as nx
import numpy as np

TIMES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
RULES = ("relax", "mix", "contrast", "slowgap")
EPS = 1e-12


def nearest(t):
    return min(TIMES, key=lambda x: (round(abs(t-x), 11), x))


def mixing_time(p, pi, epsilon=0.25):
    """First integer t with maximum TV to stationarity <= epsilon.

    Bracket by doubling then build the last failing time in binary. Matrices
    are never rounded for the transport calculation.
    """
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must lie in (0,1)")

    def mixed(m):
        return np.abs(m-pi).sum(axis=1).max() <= 2*epsilon + 2e-14

    if 1-min(pi) <= epsilon:
        return 0
    powers = [p]
    while not mixed(powers[-1]):
        if len(powers) >= 48:
            raise ArithmeticError("cannot bracket TV threshold")
        powers.append(powers[-1] @ powers[-1])
    t, last = 0, np.eye(len(pi))
    for k in reversed(range(len(powers)-1)):
        probe = last @ powers[k]
        if not mixed(probe):
            t += 2**k
            last = probe
    return t+1


def peak(a, b):
    """Continuous maximum on t>=1 of a**t - b**t."""
    if not 0 <= b <= a < 1:
        raise ValueError("need 0 <= b <= a < 1")
    if b <= EPS or a-b <= EPS:
        return 1.
    alpha, beta = -math.log(a), -math.log(b)
    return max(1., math.log1p((beta-alpha)/alpha)/(beta-alpha))


def trace_peak(modes):
    """Continuous trace-contrast optimum. Eigenvalues sorted, omit lambda_1."""
    a = modes[0]
    rest = modes[modes < a-EPS]
    if not len(rest):
        return 1.
    alpha = -math.log(a)
    ratios = -np.log(rest[rest>EPS])/alpha

    def rising(x):
        return np.sum(ratios*np.exp(-(ratios-1)*x)) > len(rest)

    if alpha >= 1 or not rising(alpha):
        return 1.
    lo, hi = alpha, 1.
    for _ in range(60):
        x = (lo+hi)/2
        if rising(x):
            lo = x
        else:
            hi = x
    return (lo+hi)/(2*alpha)


def grid_max(values):
    high = max(values)
    return next(t for t,x in zip(TIMES,values,strict=True) if high-x <= EPS)


def describe(g):
    if (len(g)<2 or g.is_directed() or g.is_multigraph() or
            nx.number_of_selfloops(g) or not nx.is_connected(g)):
        raise ValueError("expected one simple connected component with edges")
    a = nx.to_numpy_array(g, weight=None, dtype=float)
    d = a.sum(1)
    p = (np.eye(len(d)) + a/d[:, None])/2
    sym = a/np.sqrt(d[:,None]*d[None,:])
    modes = np.clip((1+np.linalg.eigvalsh(sym)[-2::-1])/2, 0., 1.)
    modes[modes<EPS] = 0.
    slow = float(modes[0])
    modes[slow-modes<=EPS] = slow
    rest = modes[modes<slow]
    b = float(rest[0]) if len(rest) else slow
    gap = 1-slow
    mt = mixing_time(p, d/d.sum())
    tc = trace_peak(modes)
    ts = peak(slow,b)
    return dict(n=len(g), gap=gap, t_rel=1/gap, t_mix=mt, c_mix=gap*mt,
                t_contrast=tc, c_contrast=gap*tc, t_slowgap=ts, c_slowgap=gap*ts,
                relax=nearest(1/gap), mix=nearest(mt),
                contrast=grid_max([slow**t - np.mean(modes**t) for t in TIMES]),
                slowgap=grid_max([slow**t-b**t for t in TIMES]))


def choices(g):
    stats = describe(g)
    return {name:stats[name] for name in RULES}
