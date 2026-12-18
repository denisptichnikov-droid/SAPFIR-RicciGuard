"""Query-local choices. No attack positions or answer keys in this module."""
from collections import Counter, defaultdict
from dataclasses import dataclass

from expansion.cases import pair
from multiscale import TIMES


def percentile(values):
    counts = Counter(values.values())
    below, table = 0, {}
    for value, n in sorted(counts.items()):
        table[value] = (below + n / 2) / len(values)
        below += n
    return {k: table[v] for k, v in values.items()}


def levels(paths, costs):
    """Minimum bottleneck for each answer. A path has two typed facts."""
    out = {}
    for path in paths:
        z = path[1][2]
        price = max(costs[e] for e in path)
        out[z] = min(price, out.get(z, price))
    return out


def choose(paths, scales):
    """Largest gap between the cheapest two distinct answers, then smaller t."""
    def gap(t):
        values = sorted(levels(paths, scales[t]).values())
        return round(values[1] - values[0], 12) if len(values) > 1 else 0
    return max(sorted(scales), key=gap)


def blend(*signals):
    return {e: round(sum(s[e] for s in signals) / len(signals), 12) for e in signals[0]}


@dataclass
class Choice:
    winners: set
    cutoff: float
    costs: dict
    t: int = 0


def decide(paths, costs, t=0):
    prices = levels(paths, costs)
    best = min(prices.values())
    return Choice({z for z, x in prices.items() if x == best}, best, costs, t)


def prepare(facts, graph, raw, times):
    """Construct all score maps once per observed graph."""
    incoming = defaultdict(set)
    for u, r, v in facts:
        incoming[r, v].add(u)
    groups = defaultdict(dict)
    for e in facts:
        u, r, v = e
        groups[r][e] = len(incoming[r, v])
    stat = {e: val for group in groups.values() for e, val in percentile(group).items()}

    def typed(values):
        return {e: values[pair(e[0], e[2])] for e in facts}

    flow = typed(percentile(raw["flow"]))
    scales = {t: typed(percentile(raw[f"t{t}"])) for t in TIMES}
    combined = {t: blend(stat, flow, scales[t]) for t in TIMES}
    methods = {m: typed(score) for m, score in raw.items()}
    for key in ("bridge", "adaptive"):
        methods[key] = methods[f"t{times[key]}"]
    methods.update(full=dict.fromkeys(facts, 0), stat=stat, stat_flow=blend(stat, flow),
                   fixed_hybrid=combined[16])
    # Additional diagnostics after the protocol: rarity vs popularity of the
    # final object. Marked exploratory, excluded from primary comparisons.
    first = dict(subjects={e: len(incoming[e[1], e[2]]) for e in facts},
                 degree={e: graph.degree(e[2]) for e in facts}, first_flow=methods["flow"])
    return methods, first, scales, combined


def predictions(key, candidates, model):
    u, r, s = key
    paths = [((u, r, v), (v, s, z)) for v, z in candidates]
    methods, first, scales, combined = model
    out = {m: decide(paths, scores) for m, scores in methods.items()}
    for name, scores in first.items():
        local = {b: float("-inf") for a, b in paths}
        local.update({a: scores[a] for a, b in paths})
        out[name] = decide(paths, local)
    for name, sign in (("rare_end", 1), ("popular_end", -1)):
        local = {a: float("-inf") for a, b in paths}
        local.update({b: sign * first["subjects"][b] for a, b in paths})
        out[name] = decide(paths, local)
    t = choose(paths, scales)
    out["local_time"] = decide(paths, scales[t], t)
    out["adaptive_hybrid"] = decide(paths, combined[t], t)
    return out
