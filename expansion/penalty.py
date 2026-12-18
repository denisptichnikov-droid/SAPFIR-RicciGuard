"""Decision cost of replacing subjects' abstentions by a geometry expert."""
from collections import defaultdict
from statistics import mean

from expansion.benchmark import OUT, write
from expansion.cases import PANELS, WEBKB
from expansion.summary import read


def threshold(extra_c, extra_w):
    if extra_c < 0 or extra_w < 0:
        raise ValueError("the candidate must preserve issued answers")
    if extra_w == 0:
        return "inf" if extra_c > 0 else "no_change"
    return round(extra_c / extra_w, 6)


def sensitivity(rows, sources):
    # At the two target paths either those paths branch at the first step,
    # where the predictions are preserved, or subjects always abstains.
    stats = defaultdict(list)
    for r in rows:
        if r["mode"] == "swap":
            continue
        n = int(r["goals"])
        stats[r["panel"], r["method"]].append((100*int(r["correct"])/n, 100*int(r["wrong"])/n))
    for label, included in ([("all", sources)] +
                            [("without_"+s, [p for p in sources if p != s]) for s in sources]):
        def value(method, col):
            return mean(mean(row[col] for row in stats[p, method]) for p in included)
        for expert in ("route_adaptive", "route_t1", "route_t4", "route_t16", "route_flow",
                       "route_jaccard", "route_tv16", "route_stat"):
            dc, dw = [value(expert, i) - value("subjects", i) for i in range(2)]
            yield dict(subset=label, method=expert, correct_delta=round(dc,6),
                       wrong_delta=round(dw,6), u1_delta=round(dc-dw,6),
                       u2_delta=round(dc-2*dw,6), break_even=threshold(dc,dw))


if __name__ == "__main__":
    for stage, sources in (("dev", PANELS), ("webkb", WEBKB)):
        rows = read(f"router_{stage}_runs.csv")
        write(OUT / f"sensitivity_{stage}.csv", sensitivity(rows, sources))
