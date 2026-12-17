"""Reproduce the query-local experiment in SURGERY_PROTOCOL.md."""
from collections import defaultdict
from pathlib import Path
import random

import external as ex
from flow_effect import PANELS
import hybrid4_data as hd
import hybrid4_geometry
import multi_run as mr
import multi_summary as ms
from query_surgery import select
import ricciguard as rg
import scale_benchmark as sb

OUT = Path(__file__).resolve().parent / "results" / "surgery"
EDGE = ("flow", "t1", "t16", "tv16", "betweenness", "jaccard", "common")
METHODS = (*EDGE, "full", "first_flow", "degree", "subjects", "leiden")
METRICS = ("target", "wrong", "abstain", "joint", "expected", "u1", "u2", "u5",
           "overall", "clean")


def cases(panel):
    """Rebuild the typed facts of scale_benchmark.panel, retaining the queries."""
    if panel in hd.DATASETS:
        data = hd.dataset(panel)
        for seed in PANELS[panel]:
            facts, keys, answers, focus, edits = hd.instance(data, seed)
            ix = hd.index(facts)
            queries, position = [], {}
            for i, ((u, r, s), ans) in enumerate(zip(keys, answers, strict=True)):
                if len(ans) == 1:
                    position[i] = len(queries)
                    v = hd.paths(ix, (u, r, s))[0][0]
                    queries.append((u, r, v, s, ans[0]))
            ids = [position[i] for i in focus]
            assert [queries[i][:2] for i in ids] == [e[:2] for e in edits["cycle"]]
            yield seed, facts, queries, ids, edits["cycle"]
        return
    bases, qs = (ex.geo if panel.endswith("geo") else ex.wiki)()
    opts = sb.unseen_options(bases, qs)[0] if panel.startswith("fresh_") else ex.choices(bases, qs)
    if panel.endswith("hubs"):
        extended = mr.hubs(bases)
        old = sorted(ex.graph(bases))
        new = sorted(set(ex.graph(extended))-set(old))
    for seed in PANELS[panel]:
        facts, queries, ids, edits = ex.instance(bases, qs, opts, seed)
        if panel.endswith("hubs"):
            rng = random.Random(seed)
            rename = {}
            for nodes in (old, new):
                perm = nodes.copy()
                rng.shuffle(perm)
                rename.update(zip(nodes, perm, strict=True))
            facts = [(rename[u], r, rename[v]) for u, r, v in extended]
        yield seed, facts, queries, ids, edits


def scores(panel, graph, facts):
    lengths = hybrid4_geometry.geometry(graph)[1] if panel in hd.DATASETS else None
    raw = mr.score(graph, panel.endswith("hubs"), flow_lengths=lengths)
    raw["tv16"] = sb.tv_scores(graph, {16})[16]
    out = {m: {e: round(float(x), 12) for e, x in raw[m].items()} for m in EDGE}
    incoming = defaultdict(set)
    for u, r, v in facts:
        incoming[r, v].add(u)
    return dict(out, full=dict.fromkeys(out["flow"], 0), first_flow=out["flow"],
                degree=dict(graph.degree), subjects={k: len(v) for k, v in incoming.items()})


def step_keys(method, u, r, v, z):
    if method == "degree":
        return (v,)
    if method == "subjects":
        return ((r, v),)
    if method == "first_flow":
        return (mr.pair(u, v),)
    return mr.pair(u, v), mr.pair(v, z)


def decide(method, costs, u, r, candidates):
    """Only typed candidate paths and observed features, without gold or edits."""
    paths = defaultdict(list)
    for v, z in candidates:
        paths[z].append(step_keys(method, u, r, v, z))
    return select(paths, costs)


def joint(method, costs, threshold, q, added):
    # Killing only the second hop of a false path does not mask the insertion.
    u, r, v, _, z = q
    correct = step_keys(method, u, r, v, z)
    inserted = step_keys(method, u, r, added, z)[0]
    return all(costs[k] <= threshold for k in correct) and costs[inserted] > threshold


def record(panel, seed, method, goals, n, correct, wrong, ties, kept, overall, clean):
    abstain = goals - correct - wrong
    assert 0 <= ties <= abstain and 0 <= kept <= correct <= overall <= n
    return dict(panel=panel, seed=seed, method=method, goals=goals, n=n,
                target=correct, wrong=wrong, abstain=abstain, joint=kept,
                expected=correct+ties/2, u1=correct-wrong, u2=correct-2*wrong,
                u5=correct-5*wrong, overall=overall, clean=clean)


def evaluate(panel, seed, facts, queries, ids, edits, base):
    observed = facts+edits
    g, h = ex.graph(facts), ex.graph(observed)
    targets = dict(zip(ids, [w for _, _, w in edits], strict=True))
    n, goals = len(queries), len(ids)
    assert n == int(base["n"]) and goals == len(targets) == int(base["goals"])
    assert ex.statuses(facts, queries, None) == "C"*n
    p, q = rg.leiden(g, seed), rg.leiden(h, seed)
    clean = ex.statuses(facts, queries, p).count("C")
    post = ex.statuses(observed, queries, q)
    focus = "".join(post[i] for i in ids)
    kept = sum(q[u] == q[v] == q[z] != q[targets[i]]
               for i in ids for u, _, v, _, z in [queries[i]])
    leiden = record(panel, seed, "leiden", goals, n, focus.count("C"), focus.count("W"),
                    focus.count("X"), kept, post.count("C"), clean)
    for key in ("clean", "overall", "target", "joint"):
        assert leiden[key] == int(base[key]), (panel, seed, key)
    yield leiden
    ix = hd.index(observed)
    questions = []
    for i, (u, r, v, s, z) in enumerate(queries):
        candidates = hd.paths(ix, (u, r, s))
        ends = {end for _, end in candidates}
        assert z in ends
        if i in targets:
            assert len(ends) == 2 and (v, z) in candidates
        # A nonempty set of paths to just one answer always gives that answer.
        if len(ends) > 1:
            questions.append((i, u, r, z, candidates))
    for method, costs in scores(panel, h, observed).items():
        correct = wrong = ties = kept = 0
        overall = n-len(questions)
        for i, u, r, z, candidates in questions:
            winners, threshold = decide(method, costs, u, r, candidates)
            right = winners == {z}
            overall += right
            if i in targets:
                correct += right
                wrong += len(winners) == 1 and not right
                ties += len(winners) > 1
                kept += joint(method, costs, threshold, queries[i], targets[i])
        assert correct + wrong + ties == goals
        yield record(panel, seed, method, goals, n, correct, wrong, ties, kept, overall, n)


def lists(panel):
    """Each distinct clean list query once, without ID permutations."""
    if panel not in hd.DATASETS:
        return []
    facts, gold, _ = hd.dataset(panel)
    ix = hd.index(facts)
    lengths = {k: round(float(x), 12) for k, x in ex.lengths(ex.graph(facts)).items()}
    n = exact = retained = total = 0
    for key, answers in gold.items():
        if len(answers) > 1:
            u, r, _ = key
            winners, _ = decide("flow", lengths, u, r, hd.paths(ix, key))
            assert winners.issubset(answers)
            n += 1
            exact += winners == set(answers)
            retained += len(winners)
            total += len(answers)
    if not n:
        return []
    return [dict(panel=panel, method=m, lists=n, exact=a, narrowed=n-a, retained=b,
                 gold=total, exact_pct=sb.fmt(100*a/n), recall_pct=sb.fmt(100*b/total))
            for m, a, b in (("full", n, total), ("flow", exact, retained))]


def run(panel):
    baseline = {int(r["seed"]): r for r in sb.load_panel(panel)["leiden"]}
    rows = [r for case in cases(panel) for r in evaluate(panel, *case, baseline[case[0]])]
    print(panel, {m: sum(r["u1"] for r in rows if r["method"] == m) for m in METHODS}, flush=True)
    return rows, lists(panel)


def summarize(rows):
    index = {(r["panel"], r["seed"], r["method"]): r for r in rows}
    if len(index) != len(rows) or len(index) != len(METHODS)*sum(map(len, PANELS.values())):
        raise ValueError("unexpected number of matched rows")
    summary, paired = [], []
    for panel, seeds in PANELS.items():
        weights = ms.boot(len(seeds))
        flow = [index[panel, s, "flow"] for s in seeds]
        for method in METHODS:
            control = [index[panel, s, method] for s in seeds]
            summary_row = dict(panel=panel, method=method, runs=len(seeds),
                               goals=sum(r["goals"] for r in flow), n=sum(r["n"] for r in flow))
            for metric in METRICS:
                key = "n" if metric in ("overall", "clean") else "goals"
                den = [r[key] for r in flow]
                assert den == [r[key] for r in control]
                stats = ms.calc([r[metric] for r in flow], [r[metric] for r in control], weights, den)
                summary_row[metric] = sb.fmt(stats["reference_value"])
                if method != "flow":
                    paired.append(dict(panel=panel, baseline=method, metric=metric,
                                       flow_pct=sb.fmt(stats["value"]),
                                       reference_pct=sb.fmt(stats["reference_value"]),
                                       delta_pp=sb.fmt(stats["delta"]), lo_pp=sb.fmt(stats["lo"]),
                                       hi_pp=sb.fmt(stats["hi"])))
            summary.append(summary_row)
    return summary, paired


def main():
    data = [run(p) for p in PANELS]
    rows = [r for runs, _ in data for r in runs]
    summary, paired = summarize(rows)
    OUT.mkdir(exist_ok=True)
    sb.write_csv(OUT / "runs.csv", rows)
    sb.write_csv(OUT / "summary.csv", summary)
    sb.write_csv(OUT / "paired.csv", paired)
    sb.write_csv(OUT / "lists.csv", [r for _, multi in data for r in multi])


if __name__ == "__main__":
    main()
