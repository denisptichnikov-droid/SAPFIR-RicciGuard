"""The Microsoft subset must retain the graphs and edits of the parent sample."""
import csv
import hashlib
import unittest

import ms_hotpot as ms


class TestMicrosoftHotpot(unittest.TestCase):
    def test_intersection_and_seed_identity(self):
        ids = ms.selected()
        digest = hashlib.sha256("".join(i + "\n" for i in ids).encode("ascii")).hexdigest()
        self.assertEqual(digest, "5ad26c8c97d5e49ca1d20cc79b383586b32b21d380d672f573a86b60754583be")
        rows = ms.matched_rows(ids)
        self.assertEqual(len(rows), 83 * 3 * 6)
        docs = ms.hp.source()
        for row in rows:
            self.assertEqual(row["id"], docs[row["seed"]-8000]["id"])
            self.assertEqual(row["joint"], row["post"] * row["separated"])

    def test_paired_subset_summary(self):
        ids = ms.selected()
        stats = list(ms.hp.summarize(ms.matched_rows(ids), len(ids)))
        with (ms.OUT / "summary.csv").open(encoding="utf-8", newline="") as src:
            self.assertEqual(list(csv.DictReader(src)),
                             [{k: str(v) for k, v in r.items()} for r in stats])
        self.assertEqual(len(stats), 3 * 6 * 4)
        counts = {(r["knn"], r["method"]): r["count"] for r in stats if r["metric"] == "joint"}
        for method, expected in (("leiden", [14, 18, 22]), ("flow", [11, 19, 22]),
                                 ("t16", [14, 19, 14])):
            self.assertEqual([counts[k, method] for k in (1, 2, 3)], expected)
