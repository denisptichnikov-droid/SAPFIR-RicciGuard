"""Verify SciFact documents and evidence references. No fitting or scoring."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "build" / "expansion" / "evidence"
REV = "267b1ba4b277d896e414f19518c0248f64c7534a"
BASE = f"https://raw.githubusercontent.com/ZhiweiZhang97/ARSJointModel/{REV}/data"
HASHES = {
    "corpus": "b8d6c89624cb2ed74dee8938effc4f5d8bd2086887880af8110d64be4ceade62",
    "claims_train": "f4c8fa82d8bd0653a9cc8d61a6ea48c25eacea64e90af5dbf390ebb1b74372f0",
    "claims_dev": "86f0435d08fdb65d1aa41d1472684f57e6e71930626497bdf4d7a9ec1a632217",
}


def load(name, download):
    path = CACHE / f"{name}.jsonl"
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urlopen(f"{BASE}/{path.name}", timeout=90) as response:
            raw = response.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Run prepare.py --download first.")
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"{path.name}: SHA-256 mismatch")
    rows = list(map(json.loads, raw.splitlines()))
    if not path.exists():
        path.write_bytes(raw)
    return rows


def inventory(docs, splits):
    corpus = {d["doc_id"]: len(d["abstract"]) for d in docs}
    if len(corpus) != len(docs):
        raise ValueError("Duplicate document")
    seen_ids, texts, evidence, cited = set(), {}, {}, {}
    stats = dict(revision=REV, documents=len(corpus), sentences=sum(corpus.values()))
    for split, rows in splits.items():
        labels = Counter()
        alternatives = links = need_multiple = 0
        texts[split], evidence[split], cited[split] = set(), set(), set()
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError("Duplicate claim ID")
            seen_ids.add(row["id"])
            texts[split].add(row["claim"])
            if not set(row["cited_doc_ids"]).issubset(corpus):
                raise ValueError("Unknown citation")
            cited[split].update(row["cited_doc_ids"])
            signs, sizes = set(), []
            for key, groups in row["evidence"].items():
                doc = int(key)
                if doc not in corpus or not groups:
                    raise ValueError("Missing document or empty evidence groups")
                evidence[split].add(doc)
                links += 1
                for group in groups:
                    signs.add(group["label"])
                    ix = group["sentences"]
                    if not ix or any(type(i) is not int or not 0 <= i < corpus[doc] for i in ix):
                        raise ValueError("Invalid evidence sentence index")
                    sizes.append(len(set(ix)))
                    alternatives += 1
            if signs - {"SUPPORT", "CONTRADICT"}:
                raise ValueError("Unexpected polarity")
            labels["+".join(sorted(signs)) or "NO_ANNOTATED_EVIDENCE"] += 1
            need_multiple += bool(sizes) and min(sizes) > 1
        stats[split] = dict(claims=len(rows), distinct_texts=len(texts[split]),
                            claims_by_label=dict(labels), evidence_docs=len(evidence[split]),
                            claim_doc_pairs=links, rationale_sets=alternatives,
                            only_multisentence_rationales=need_multiple)
    stats["distinct_texts"] = len(set.union(*texts.values()))
    stats["overlap"] = dict(texts=len(set.intersection(*texts.values())),
                            evidence_docs=len(set.intersection(*evidence.values())),
                            cited_docs=len(set.intersection(*cited.values())))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing files (CC BY-NC 2.0)")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    stats = inventory(load("corpus", args.download),
                      {s: load("claims_" + s, args.download) for s in ("train", "dev")})
    if stats != json.loads((HERE / "inventory.json").read_bytes()):
        raise ValueError(f"Unexpected inventory: {stats}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
