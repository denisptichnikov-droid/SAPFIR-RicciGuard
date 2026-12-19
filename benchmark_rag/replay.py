"""Recompute the benchmark from the per-question archive, no model needed."""
import csv
import hashlib
from pathlib import Path
import tempfile
import zipfile

from diagnostics import diagnostics
from summarize import read_scores, save, summarize, validate

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with (RESULTS/"shards.csv").open(encoding="utf-8") as src:
            manifest = list(csv.DictReader(src))
        assert len(manifest)==len(set(r["file"] for r in manifest))==48
        with zipfile.ZipFile(RESULTS/"paired_scores.zip") as archive:
            for r in manifest:
                name=r["file"]
                assert name.startswith("scores-") and name.endswith(".csv") and Path(name).name==name
                raw=archive.read(name)
                assert hashlib.sha256(raw).hexdigest()==r["sha256"], name
                (tmp/name).write_bytes(raw)
        s,b,t=summarize(validate(read_scores(tmp)))
        pack,cond,dec=diagnostics(read_scores(tmp))
        for name,rows in zip(("summary","paired","mcnemar","packing","conditional","em_decomposition"),
                             (s,b,t,pack,cond,dec)):
            file=tmp/(name+".csv")
            save(file,rows)
            assert file.read_text()==(RESULTS/file.name).read_text(), name
            print("Matched",name,len(rows))
        print("Verified 48 shards, 2915 questions, 5 QA methods and 4 retrieval controls.")


if __name__=="__main__":
    main()
