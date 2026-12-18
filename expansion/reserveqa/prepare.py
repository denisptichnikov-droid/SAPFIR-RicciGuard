"""Verify the frozen StrategyQA input and inventory its annotations, without scoring."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "build" / "expansion" / "reserveqa"
REV = "1ba1e97452e189569357876f2854b01357ffbe37"
BASE = f"https://raw.githubusercontent.com/eladsegal/strategyqa/{REV}/data/strategyqa"
FILES = {
    "train": (2061, "0f72560b8a6fad3db847d2f1a7524fb087297843bb45a8d3245ffd68cbe0de12"),
    "dev": (229, "0d94842ffb022db8fd5ecd2168b785d5cf67f6faf64f665476bad544a3eb9dde"),
}
FLAGS = {"operation": 0, "no_evidence": -1}


def load(split, download):
    path = CACHE / f"{split}.json"
    n, checksum = FILES[split]
    if path.exists():
        raw = path.read_bytes()
    elif download:
        with urlopen(f"{BASE}/{path.name}", timeout=70) as response:
            raw = response.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Run prepare.py --download first.")
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"{split}: SHA-256 mismatch")
    rows = json.loads(raw)
    if len(rows) != n:
        raise ValueError(f"{split}: expected {n} questions")
    if not path.exists():
        path.write_bytes(raw)
    return rows


def inventory(data):
    qids, paragraphs = set(), set()
    for rows in data.values():
        for q in rows:
            if q["qid"] in qids or type(q["answer"]) is not bool:
                raise ValueError("Duplicate qid or invalid answer")
            qids.add(q["qid"])
            for ev in q["evidence"]:
                if len(ev) != len(q["decomposition"]):
                    raise ValueError("Misaligned evidence")
                for step in ev:
                    for part in step:
                        if isinstance(part, list):
                            if not part or any(not re.fullmatch(r".+-[0-9]+", p) for p in part):
                                raise ValueError("Unknown paragraph format")
                            paragraphs.update(part)
                        elif part not in FLAGS:
                            raise ValueError("Unknown evidence marker")

    def title(p):
        return p.rsplit("-", 1)[0]

    titles = sorted({title(p) for p in paragraphs})
    title_ids = {t: i for i, t in enumerate(titles, 1)}
    para_ids = {p: i for i, p in enumerate(sorted(paragraphs), 1)}
    owners = [0] + [title_ids[title(p)] for p in para_ids]

    def encode(part):
        return [para_ids[p] for p in part] if isinstance(part, list) else FLAGS[part]

    def qualifies(annotation):
        # Never combine steps from different annotations to meet the threshold.
        refs = [{owners[p] for group in step if isinstance(group, list) for p in group}
                for step in annotation]
        return (all(FLAGS["no_evidence"] not in step for step in annotation)
                and sum(map(bool, refs)) >= 2 and len(set().union(*refs)) >= 2)

    questions, seen = [], {}
    for split, rows in data.items():
        for row, q in enumerate(rows):
            evidence = [[[encode(part) for part in step] for step in ev]
                        for ev in q["evidence"]]
            group = seen.setdefault(q["question"], len(seen))
            questions.append(dict(split=split, row=row, group=group, evidence=evidence,
                                  candidate=any(map(qualifies, evidence))))
    projection = dict(article_by_paragraph=owners, questions=questions)
    stats = dict(revision=REV, questions=len(questions), distinct_texts=len(seen),
                 facts=sum(len(q["facts"]) for rows in data.values() for q in rows),
                 paragraphs=len(para_ids), titles=len(titles),
                 candidates=sum(q["candidate"] for q in questions),
                 candidate_texts=len({q["group"] for q in questions if q["candidate"]}),
                 by_split={split: dict(rows=len(rows),
                                       candidates=sum(q["candidate"] for q in questions
                                                      if q["split"] == split))
                           for split, rows in data.items()})
    return projection, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing source files")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    projection, stats = inventory({split: load(split, args.download) for split in FILES})
    raw = json.dumps(projection, separators=(",", ":"), sort_keys=True).encode()
    stats["projection_sha256"] = sha256(raw).hexdigest()
    if stats != json.loads((HERE / "inventory.json").read_bytes()):
        raise ValueError(f"Inventory differs from the frozen source: {stats}")
    (CACHE / "evidence.json").write_bytes(raw)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
