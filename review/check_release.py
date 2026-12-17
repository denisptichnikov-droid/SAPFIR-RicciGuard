"""Check the numbers in the TwoStages LaTeX sources against published CSVs.

Run python review/check_release.py. No external dependencies or file writes.
This is a release consistency check, not a fresh bootstrap or PDF parser.
"""
import csv
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PANELS = {"Geo": "fresh_geo", "2Wiki": "fresh_twowiki", "HeldWiki": "heldwiki",
          "Royal92": "kinship", "OpenFootball": "media", "Nobel": "nobel"}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def rows(path):
    return list(csv.DictReader(read(path).splitlines()))


def require(condition, label):
    if not condition:
        raise ValueError(f"Release mismatch: {label}")


def check_values(label, shown, expected, digits):
    # Allow either convention at exact decimal half-steps (e.g. 40.625).
    require(len(shown) == len(expected), f"{label} width: {shown}")
    for i, (actual, wanted) in enumerate(zip(shown, expected)):
        require(abs(float(actual) - float(wanted)) <= 0.5 * 10**(-digits) + 0.00000051,
                f"{label} field {i+1}: {actual} vs {wanted}")


def russian(x, digits=2):
    return f"{float(x):+.{digits}f}".replace(".", ",").replace("-", "−")


def indexing(slide, paper):
    ms = {(r["panel"], r["method"], r["metric"]): r
          for r in rows("review/microsoft/sensitivity.csv") if r["ref"] == "leiden"}
    for label, method in (("Поток", "flow_pre"), (r"$\kappa_{16}$", "t16_pre")):
        j = ms["original", method, "joint"]
        s = ms["original", method, "separated"]
        require(f"Leiden/{j['ref_count']}/{s['ref_count']}/" in slide, "Leiden bar")
        require(f"{label} + Leiden/{j['count']}/{s['count']}/" in slide, label)
    for panel in ("original", "repeat"):
        j = ms[panel, "t16_pre", "joint"]
        c, b, n = (int(j[k]) for k in ("count", "ref_count", "n"))
        diff = 100 * (c - b) / n
        check_values(panel, [j["delta_pp"]], [diff], 6)
        require(russian(diff) in slide and f"+{diff:.2f}" in paper, panel)
        require(f"from {b} to {c}" in paper, panel + " counts")
        require(f"[{float(j['lo_pp']):.2f},{float(j['hi_pp']):.2f}]" in paper, panel + " CI")
        if panel == "original":
            require(f"{c-b} из {n}" in slide, "joint gain")
            require(f"{russian(j['lo_pp'])} до {russian(j['hi_pp'])}" in slide, "joint CI")
            s = ms[panel, "t16_pre", "separated"]
            require(f"на {int(s['count'])-int(s['ref_count'])} отсечение" in slide, "cut gain")
        else:
            require(f"{c} против {b}" in slide, "repeat counts")
    data = {(r["panel"], r["method"], r["metric"]): float(r["lo"])
            for r in rows("results/hybrid_index/paired.csv") if r["baseline"] == "leiden"}
    panels = {p for p, _, _ in data}
    require(len(panels) == 10 and "десяти наборов" in slide, "panel count")
    for p in panels:
        for m in ("flow", "t16", "random", "tv16"):
            require(not (data[p, m, "target"] > 0 and data[p, m, "overall"] >= -1
                         and data[p, m, "clean"] >= -5), f"combined criterion {p}/{m}")
    print("OK slide 2: Microsoft bars, repeat, joint intervals and 10-panel criterion")


def triplet(r):
    return [r[k] for k in ("u1_delta", "u1_lo", "u1_hi")]


def retrieval(slide, paper):
    access = {(r["panel"], r["access"]): r for r in rows("review/access.csv")}
    holm = {(r["panel"], r["access"]): float(r["holm6"]) for r in rows("review/holm.csv")}
    summary = {(r["panel"], r["method"]): r for r in rows("results/surgery/summary.csv")}
    total = runs = 0
    for name, p in PANELS.items():
        a, b = access[p, "all"], access[p, "leiden"]
        total += int(a["goals"])
        runs += int(a["runs"])
        label = "География" if name == "Geo" else name
        chart = re.search(re.escape(label) + r"/([-\d.]+)/([-\d.]+)/([-\d.]+)/\{([^}]+)\}", slide)
        require(chart, f"{label} chart row")
        check_values(label, chart.groups()[:3], triplet(a), 4)
        require(chart[4] == russian(a["u1_delta"], 1), f"{label} chart annotation")
        lines = [line for line in paper.splitlines() if line.startswith(name + " &")]
        require(len(lines) == 2, f"{name} paper rows")
        numbers = [re.findall(r"-?\d+(?:\.\d+)?", line.split("&", 1)[1]) for line in lines]
        check_values(name, numbers[0], [a["goals"], *triplet(a), b["plain_conflicts"], *triplet(b)], 2)
        flow = summary[p, "flow"]
        check_values(name, numbers[1], [flow[k] for k in
                     ("target", "wrong", "abstain", "u1", "u2", "overall")], 1)
        for r in (a, b):
            gain = int(r["flow_target"]) - int(r["plain_target"]) - int(r["flow_wrong"]) + int(r["plain_wrong"])
            check_values(name, [r["u1_delta"]], [100 * gain / int(r["goals"])], 6)
    require(f"{total:,} target" in paper and f"{runs} runs" in paper, "paper sample")
    for mode, count, words in (("all", 5, "пяти графах из шести"),
                               ("leiden", 3, "трёх графах из шести")):
        wins = {p for p in PANELS.values() if float(access[p, mode]["u1_lo"]) > 0}
        require(len(wins) == count and words in slide, mode + " positive intervals")
        expected = wins if mode == "all" else {"fresh_twowiki"}
        require({p for p in PANELS.values() if holm[p, mode] < .05} == expected, mode + " Holm")
    require("только на 2Wiki" in slide and "only 2Wiki" in paper, "Holm text")
    wiki = access["fresh_twowiki", "leiden"]
    for k in ("target", "wrong", "abstain"):
        before, after = wiki["plain_" + k], wiki["flow_" + k]
        require(f"from {before} to {after}" in paper, "paper 2Wiki " + k)
        if k != "abstain":
            require(f"{after} вместо {before}" in slide, "slide 2Wiki " + k)
    for m in ("jaccard", "flow"):
        require(russian(summary["kinship", m]["u1"], 1) in slide, "Royal92 " + m)
    print("OK slide 3 and paper: 6 panels, utility, intervals, counts, Holm and Royal92")


if __name__ == "__main__":
    _, _, second, third = read("presentation/RicciGuard_TwoStages.tex").split(r"\begin{Slide}")
    article = read("paper/RicciGuard_TwoStages.tex")
    indexing(second, article)
    retrieval(third, article)

