"""Query-local thresholds for a fixed finite set of non-empty evidence paths.

paths maps each distinct answer to a non-empty sequence of candidate paths.
A path is a non-empty sequence of hashable edge keys. Supply finite scores
(larger means less trusted) in any common units. No training labels or K.
"""
from math import inf, isfinite


def thresholds(paths, scores):
    """Least cutoff allowing at least one path to each answer."""
    def bottleneck(path):
        values = [scores[e] for e in path]
        if not values or not all(map(isfinite, values)):
            raise ValueError("expected a nonempty path with finite scores")
        return max(values)

    return {answer: min(bottleneck(p) for p in candidates)
            for answer, candidates in paths.items()}


def select(paths, scores):
    """Return all winners, including ties. Only a singleton merits a decision."""
    levels = thresholds(paths, scores)
    cutoff = min(levels.values(), default=None)
    return frozenset(a for a, v in levels.items() if v == cutoff), cutoff


def radius(paths, scores):
    """Distance in score sup norm to loss of a unique answer, before rounding."""
    values = sorted(thresholds(paths, scores).values())
    if not values:
        return None
    if len(values) == 1:
        return inf
    return (values[1] - values[0]) / 2


def certified(paths, lower, upper):
    """Unique answer for every score vector in a closed box, else empty set."""
    if any(lower[e] > upper[e] for ps in paths.values() for p in ps for e in p):
        raise ValueError("inverted score interval")
    lo = thresholds(paths, lower)
    hi = thresholds(paths, upper)
    return frozenset(a for a, top in hi.items()
                     if all(top < bottom for b, bottom in lo.items() if b != a))
