"""Verify the Flow/Leiden reanalysis without recomputing graph geometry."""
import csv
import unittest

import flow_effect as fe


def saved(name):
    with (fe.OUT / f"{name}.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


class TestFlowEffect(unittest.TestCase):
    def test_matched_denominators_and_signed_drop(self):
        row = dict(k0=2, k1=3, n=10, goals=5, inserts=5, inside_k=2,
                   joint=2, target=3, overall=7, clean=6)
        out = fe.decompose(row)
        self.assertEqual((out["separated"], out["broken_separated"], out["net_drop"]),
                         (3, 1, -1))
        for invalid in (dict(inserts=6), dict(joint=4, target=4), dict(target=1)):
            with self.assertRaises(ValueError):
                fe.decompose(row | invalid)

    def test_fresh_geo_counts(self):
        rows = fe.load("fresh_geo")
        for m, expected in zip(fe.METHODS, [(534, 64, 470), (578, 352, 226)]):
            sums = tuple(sum(rows[s, m][k] for s in fe.PANELS["fresh_geo"])
                         for k in ("separated", "broken_separated", "joint"))
            self.assertEqual(sums, expected)

    def test_all_paired_intervals(self):
        import multi_summary as ms

        paired = saved("paired")
        summary = saved("summary")
        self.assertEqual(len(paired), len(fe.PANELS) * len(fe.DEN))
        self.assertEqual(len(summary), 2 * len(paired))
        lookup = {(r["panel"], r["method"], r["metric"]): r for r in summary}
        for panel, seeds in fe.PANELS.items():
            rows = fe.load(panel)
            for result in fe.contrasts(panel, rows, fe.DEN):
                metric = result["metric"]
                self.assertIn({k: str(v) for k, v in result.items()}, paired)
                a, b = [[rows[s, m][metric] for s in seeds] for m in fe.METHODS]
                den = [rows[s, "flow"][fe.DEN[metric]] for s in seeds]
                ref = ms.calc(a, b, ms.boot(len(seeds)), den)
                for key in ("delta", "lo", "hi"):
                    self.assertAlmostEqual(float(result[key+"_pp"]), ref[key], delta=1e-6)
                for m in fe.METHODS:
                    summary_row = lookup[panel, m, metric]
                    self.assertEqual(int(summary_row["numerator"]), result[m+"_num"])
                    self.assertEqual(int(summary_row["denominator"]), sum(den))
                    self.assertEqual(summary_row["percent"], result[m+"_pct"])

    def test_common_loss_and_target_drop(self):
        runs, retention = saved("runs"), saved("retention")
        self.assertEqual(len(runs), 2 * sum(map(len, fe.PANELS.values())))
        self.assertEqual(len(retention), len(fe.PANELS) * len(fe.TARGET_DEN))
        for panel in fe.PANELS:
            rows = fe.load(panel)
            for r in runs:
                if r["panel"] != panel:
                    continue
                s, m = int(r["seed"]), r["method"]
                row = rows[s, m]
                self.assertEqual(row["target"], int(r["target"]))
                self.assertEqual(row["goals"], int(r["goals"]))
                self.assertEqual(int(r["pretarget"]) - row["target"], int(r["target_drop"]))
                self.assertTrue(0 <= int(r["common_loss"]) <= int(r["common"])
                                <= int(r["pretarget"]) <= row["goals"])
                row.update({k: int(r[k]) for k in (*fe.TARGET_DEN, "common")})
            for s in fe.PANELS[panel]:
                self.assertEqual(rows[s, "flow"]["common"], rows[s, "leiden"]["common"])
            for result in fe.contrasts(panel, rows, fe.TARGET_DEN):
                self.assertIn({k: str(v) for k, v in result.items()}, retention)
                if panel == "fresh_geo" and result["metric"] == "common_loss":
                    self.assertEqual((result["flow_num"], result["leiden_num"],
                                      result["denominator"]), (86, 139, 316))
