"""Observed TF-IDF retrieval before adding any gold documents to the graph."""
import csv

from expansion.docs import multihop as mh
from expansion.benchmark import write


def retrieval(questions, corpus, panels):
    vector = mh.vectorizer(corpus)
    docs = [vector(doc) for doc in corpus]
    support = {d["id"]: d for d in panels}
    for i, kind, query, pos in questions:
        q = vector(query)
        rank = sorted(range(len(docs)), key=lambda d: (-mh.similarity(q, docs[d]), d))
        a, b = sorted(rank.index(d) + 1 for d in pos)
        if i in support:
            data = support[i]
            gold = sorted(data["nodes"][j] for j in data["positive"])
            assert sorted(pos) == gold
            if b <= 10:
                assert data["nodes"] == sorted(rank[:10])
        yield dict(id=i, kind=kind, selected=int(i in support), best=a, worst=b)


def summarize(ranks, observations):
    available = {r["id"] for r in ranks if int(r["selected"]) and int(r["worst"]) <= 10}
    ids = {r["id"] for r in ranks if int(r["selected"])}
    assert len(ids) == 220
    for k in (1, 2, 3):
        for m in sorted({r["method"] for r in observations}):
            rows = {r["id"]: r for r in observations if int(r["knn"]) == k and r["method"] == m}
            assert rows.keys() == ids
            metrics = {key: sum(int(rows[i][key]) for i in available)
                       for key in ("clean", "post", "joint")}
            yield dict(knn=k, method=m, total=len(ids), both_in_top10=len(available),
                       **metrics, joint_pct=round(100*metrics["joint"]/len(ids), 6))


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Recompute ranks from source")
    args = parser.parse_args()
    file = mh.OUT / "retrieval.csv"
    if args.rebuild:
        write(file, list(retrieval(*mh.source(), mh.load_panels())))
    ranks = read(file)
    for label, rows in [("all", ranks), ("selected", [r for r in ranks if int(r["selected"])])]:
        print(label, len(rows), {k:sum(int(r["worst"]) <= k for r in rows) for k in (5,10,20,50)})
    data = read(mh.CACHE / "runs.csv")
    write(mh.OUT / "retrieved_summary.csv", list(summarize(ranks, data)))


if __name__ == "__main__":
    main()
