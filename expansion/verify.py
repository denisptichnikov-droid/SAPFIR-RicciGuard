"""Verify published counts and reconstruct all paired tables without graph optimization."""
from collections import Counter, defaultdict
import csv
import math

from expansion import cases, penalty, router, summary
from expansion.docs import multihop, retrieval


def match(path, records):
    with path.open(encoding="utf-8", newline="") as file:
        expected = list(csv.DictReader(file))
    actual = list(records)
    assert len(expected) == len(actual), path
    for i, (left, right) in enumerate(zip(expected, actual)):
        assert set(left) == set(right), path
        for key in left:
            if left[key] != str(right[key]):
                assert math.isclose(float(left[key]), float(right[key]), abs_tol=1e-6), (path, i, key)
    print(path.name, len(actual), "verified")


def verify_router(stage):
    sources = cases.PANELS if stage == "dev" else cases.WEBKB
    rows = summary.read(f"router_{stage}_runs.csv")
    batches = defaultdict(list)
    for r in rows:
        for k in r.keys() - {"method", "panel", "mode"}:
            r[k] = int(r[k])
        assert r["correct"] - r["wrong"] == r["u1"]
        assert r["correct"] - 2*r["wrong"] == r["u2"]
        assert r["correct"] + r["wrong"] + r["abstain"] == r["goals"]
        assert 0 <= r["joint"] <= r["correct"] <= r["overall"] <= r["n"]
        batches[r["panel"], r["mode"], r["seed"]].append(r)
    for (_, mode, _), runs in batches.items():
        by_name = {r["method"]:r for r in runs}
        assert set(by_name) == set(router.METHODS)
        for expert in router.EXPERTS:
            a = by_name["route_"+expert]
            name = expert if mode == "second" else "subjects"
            if name in by_name:
                b = by_name[name]
                assert all(a[k] == b[k] for k in ("correct", "wrong", "abstain", "joint"))
            if mode == "swap":
                assert a["u1"] == 0
    match(summary.OUT / f"router_{stage}.csv", router.summarize(rows, sources))
    match(summary.OUT / f"sensitivity_{stage}.csv", penalty.sensitivity(rows, sources))


def main():
    rows = summary.read("runs.csv")
    metrics, paired = summary.summaries(rows)
    match(summary.OUT / "summary.csv", metrics)
    match(summary.OUT / "deltas.csv", paired)
    targets = summary.read("targets.csv")
    match(summary.OUT / "by_relation.csv", summary.schemes(targets))
    grouped = defaultdict(list)
    for r in targets:
        grouped[r["panel"], r["mode"], r["seed"]].append(r)
    for r in rows:
        if r["method"] == "leiden":
            continue
        outcomes = Counter(t[r["method"]] for t in grouped[r["panel"], r["mode"], r["seed"]])
        assert [outcomes[c] for c in "CWA"] == [int(r[k]) for k in ("correct", "wrong", "abstain")]
    verify_router("dev")
    verify_router("webkb")
    multihop.load_panels()
    ranks = retrieval.read(multihop.OUT / "retrieval.csv")
    assert len(ranks) == 1169 and len({r["id"] for r in ranks}) == len(ranks)
    assert sum(int(r["worst"]) <= 10 for r in ranks) == 696
    assert sum(int(r["selected"]) and int(r["worst"]) <= 10 for r in ranks) == 146
    print("220 document graphs and 1169 document rankings verified")


if __name__ == "__main__":
    main()
