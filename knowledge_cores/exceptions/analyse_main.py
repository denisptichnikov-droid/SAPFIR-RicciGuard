"""Primary and secondary analysis of the main run, as fixed in PROTOCOL.md. usage: analyse_main.py [model]"""
import json, sys, random, collections, pathlib
H = pathlib.Path(__file__).resolve().parent
M = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
R = [r for r in map(json.loads, open(H / "answers_main.jsonl")) if r["model"] == M]
ok = {(r["id"], r["cond"]): r["ans"] == r["gold"] for r in R}
items = [x for x in json.load(open(H / "items.json")) if x["set"] == "main"]
conds = ["direct", "reason", "markup"]
missing = [(x["id"], c) for x in items for c in conds if (x["id"], c) not in ok]
print("model", M, "answers", len(R), "missing", len(missing), "unparsed", sum(r["ans"] is None for r in R))
for x in items:
    for c in conds: ok.setdefault((x["id"], c), False)  # missing counts as wrong

def acc(c, sel): s = [x for x in items if sel(x)]; return sum(ok[x["id"], c] for x in s) / len(s)
for name, sel in [("all", lambda x: True), ("E", lambda x: x["mode"] == "E"), ("I", lambda x: x["mode"] == "I")]:
    print(name, {c: round(100 * acc(c, sel), 1) for c in conds})

I = sorted({x["triple"] for x in items if x["mode"] == "I"})
by = collections.defaultdict(list)
for x in items: by[x["triple"]].append(x["id"])
def diff(ts, a="markup", b="reason"):
    ids = [i for t in ts for i in by[t]]
    return 100 * (sum(ok[i, a] for i in ids) - sum(ok[i, b] for i in ids)) / len(ids)
rng = random.Random(0)
for a, b in [("markup", "reason"), ("markup", "direct")]:
    d = diff(I, a, b); bs = sorted(diff([rng.choice(I) for _ in I], a, b) for _ in range(10000))
    lo, hi = bs[249], bs[9750]
    tag = "PRIMARY" if b == "reason" else "secondary"
    print(tag, f"{a}-{b} implicit: {d:+.1f} pp, 95% CI [{lo:+.1f}; {hi:+.1f}]",
          "-> success" if (b == "reason" and d >= 5 and lo > 0) else "")
for c in conds:
    print(c, "full triples", sum(all(ok[i, c] for i in by[t]) for t in by), "/", len(by),
          "errors", dict(collections.Counter(r["gold"] + ">" + str(r["ans"]) for r in R if r["cond"] == c and r["ans"] != r["gold"])))
dis = ["33К", "07И", "14И", "05К", "20К"]  # items where Anton disagreed with gold (14 rewritten since)
for c in conds: print(c, "Anton-disputed", sum(ok[i, c] for i in dis), "/", len(dis))
