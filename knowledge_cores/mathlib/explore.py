"""Sizes only: which Mathlib areas are feasible. Looks at no overlap statistic."""
import csv, pickle, collections, pathlib, networkx as nx
D=pathlib.Path(__file__).resolve().parent/"data"
meta={}
for r in csv.DictReader(open(D/"metrics.csv")):
    meta[r["name"]]=(r["file_module"],r["kind"],r["is_instance"]=="True",r["is_coercion"]=="True",int(r["in_degree"]))
E=set(); nall=0
for r in csv.reader(open(D/"mathlib_edges.csv")):
    nall+=1
    if r[2]=="True" and r[0]!=r[1] and r[0] in meta and r[1] in meta: E.add((r[0],r[1]))
print("edges",nall-1,"explicit kept",len(E))
pickle.dump((meta,E),open(D/"explicit.pkl","wb"))
print(collections.Counter(m[1] for m in meta.values()), "no file", sum(not m[0] for m in meta.values()))
for depth in (2,3):
    area=lambda n:".".join(meta[n][0].split(".")[:depth]) if meta[n][0].startswith("Mathlib") else None
    ar={n:area(n) for n in meta}
    by=collections.defaultdict(list)
    for a,b in E:
        if ar[a] and ar[a]==ar[b]: by[ar[a]].append((a,b))
    cnt=collections.Counter(v for v in ar.values() if v)
    rows=[]
    for k,es in by.items():
        g=nx.Graph(es); c=max(nx.connected_components(g),key=len); h=g.subgraph(c)
        rows.append((len(h),h.number_of_edges(),cnt[k],max(d for _,d in h.degree),k))
    rows.sort(reverse=True)
    print("depth",depth,"LCC_n LCC_m decls maxdeg")
    for r in rows[:45 if depth==3 else 40]: print(*r)
