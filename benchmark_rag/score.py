"""Passage-level and short-answer metrics, independent of the retriever."""
from collections import Counter
import math
import re
import string


def retrieval(q, ids, n_full):
    """Top-5 uses the original ranking. Unnumbered scores use only whole
    passages admitted to the common generation context. Every supporting
    group has unit gain on the first hit and zero gain on subsequent hits.
    """
    groups = q["support"]
    if not groups or not 0 <= n_full <= len(ids) <= 5:
        raise ValueError("Invalid reference groups or packed prefix length")
    group_of = {}
    for i, group in enumerate(groups):
        for doc in group:
            if group_of.setdefault(int(doc), i) != i:
                raise ValueError("Reference groups must be disjoint")
    first_hit = {}
    for rank, doc in enumerate(ids, 1):
        group = group_of.get(int(doc))
        if group is not None:
            first_hit.setdefault(group, rank)
    prefix = [r for r in first_hit.values() if r <= n_full]
    denominator = len(groups)
    dcg = sum(1 / math.log2(1 + r) for r in first_hit.values())
    ideal = sum(1 / math.log2(1 + r) for r in range(1, min(5, denominator) + 1))
    return {
        "complete": int(len(prefix) == denominator),
        "recall": len(prefix) / denominator,
        "mrr": 1 / min(prefix) if prefix else 0.0,
        "complete5": int(len(first_hit) == denominator),
        "recall5": len(first_hit) / denominator,
        "ndcg5": dcg / ideal,
    }


def normalize(s):
    """Common SQuAD-style lowercasing, ASCII punctuation and article removal."""
    s = str(s).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def _f1(pred, ref):
    if pred == ref:
        return 1.0
    special = {"yes", "no", "noanswer"}
    if pred in special or ref in special:
        return 0.0
    p, r = pred.split(), ref.split()
    common = sum((Counter(p) & Counter(r)).values())
    return 2 * common / (len(p) + len(r)) if common else 0.0


def answer(q, pred):
    refs = [normalize(a) for a in q["answers"]]
    if not refs:
        raise ValueError("Missing answer references")
    p = normalize("" if pred is None else pred)
    return {"em": int(p in refs), "f1": max(_f1(p, ref) for ref in refs)}


if __name__ == "__main__":
    q = {"support": [[2, 8], [5]], "answers": ["London", "The City of London"]}
    ids = [9, 8, 2, 5, 6]
    x = retrieval(q, ids, 3)
    assert (x["complete"], x["recall"], x["mrr"]) == (0, 0.5, 0.5)
    assert x["complete5"] == 1 and x["recall5"] == 1.0
    assert math.isclose(x["ndcg5"], (1/math.log2(3) + 1/math.log2(5))/(1 + 1/math.log2(3)))
    assert retrieval(q, ids, 0)["mrr"] == 0.0
    assert retrieval(q, ids, 4)["complete"] == 1
    assert retrieval(q, [8, 5, 8, 9, 2], 2)["ndcg5"] == 1.0
    assert retrieval({"support": [[], [5]]}, ids, 5)["recall5"] == 0.5
    assert retrieval({"support": [[1],[2],[3],[4],[5],[6]]}, list(range(1,6)), 5)["ndcg5"] == 1.0
    assert answer(q, "CITY of London.") == {"em": 1, "f1": 1.0}
    assert answer({"answers":["yes"]}, "Yes indeed")["f1"] == 0.0
    assert answer({"answers":["no one"]}, "no")["f1"] == 0.0
    assert answer({"answers":["noanswer"]}, "noanswer.")["em"] == 1
    assert answer({"answers":["New York York"]}, "New York")["f1"] == 0.8
    assert answer(q, "")["f1"] == 0.0
    print("All retrieval and answer metric checks passed.")
