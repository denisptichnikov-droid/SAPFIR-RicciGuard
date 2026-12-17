"""Paired document-level diagnostics restricted to Microsoft benchmark IDs."""
import argparse
import csv
import hashlib
from pathlib import Path

import hotpot_surgery as hp

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ms_hotpot"
OUT = ROOT / "results" / "ms_hotpot"
BLOB = "4fec2a9486fb3384a4a49f1c55b8f922102a6e03"


def intersect(source):
    """Check the optional upstream CSV and retain IDs in local graph order."""
    data = source.read_bytes()
    digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if digest != BLOB:
        raise ValueError("unexpected upstream CSV, use the unmodified raw file")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        ids = [r["question_id"] for r in csv.DictReader(stream)]
    if len(set(ids)) != 5491 or len(ids) != 5491:
        raise ValueError("unexpected number of distinct benchmark questions")
    pool = set(ids)
    return [d["id"] for d in hp.source() if d["id"] in pool]


def selected():
    ids = (DATA / "ids.txt").read_text(encoding="ascii").splitlines()
    pool = set(ids)
    if len(ids) != 83 or ids != [d["id"] for d in hp.source() if d["id"] in pool]:
        raise ValueError("unexpected ID set or order")
    return ids


def matched_rows(ids):
    """Filter *after* graph construction, keeping original seeds and edits."""
    expected = {8000+i: d["id"] for i, d in enumerate(hp.source()) if d["id"] in ids}
    with (hp.OUT / "runs.csv").open(encoding="utf-8", newline="") as src:
        rows = [{k: v if k in ("id", "method") else int(v) for k, v in r.items()}
                for r in csv.DictReader(src) if r["id"] in ids]
    if {r["seed"] for r in rows} != set(expected) or any(
            r["id"] != expected[r["seed"]] for r in rows):
        raise ValueError("missing or relabelled questions")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-source", type=Path, help="raw Microsoft CSV, optional")
    args = parser.parse_args()
    ids = selected()
    if args.verify_source and intersect(args.verify_source) != ids:
        raise ValueError("the intersection does not match the saved IDs")
    summary = list(hp.summarize(matched_rows(ids), len(ids)))
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "summary.csv").open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
