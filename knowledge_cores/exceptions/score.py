import json,sys,collections,pathlib
R=[json.loads(l) for l in open(pathlib.Path(__file__).resolve().parent/f"answers_{sys.argv[1]}.jsonl")]
G=collections.defaultdict(list)
for r in R: G[r["model"],r["cond"]].append(r)
for k,v in sorted(G.items()):
    t=collections.defaultdict(list); [t[r["triple"]].append(r["ans"]==r["gold"]) for r in v]
    a=lambda s:f"{sum(r['ans']==r['gold'] for r in s)}/{len(s)}"
    print(*k,"all",a(v),"E",a([r for r in v if r["mode"]=="E"]),"I",a([r for r in v if r["mode"]=="I"]),"triples",sum(map(all,t.values())),"/",len(t),"tok",round(sum(r["out_tokens"] for r in v)/len(v)),dict(collections.Counter(r["gold"]+">"+str(r["ans"]) for r in v if r["ans"]!=r["gold"])))
d={x["id"]:x for x in json.load(open(pathlib.Path(__file__).resolve().parent/"items.json"))}
E=collections.Counter(r["id"] for r in R if r["ans"]!=r["gold"])
for i,n in E.most_common(15): print(n,i,d[i]["rule"],"||",d[i]["objection"],"||",collections.Counter(r["ans"] for r in R if r["id"]==i))
