"""Post hoc. Attribute proposed links to decomposition edges only after retrieval."""
import json,re,hashlib
import numpy as np
from pathlib import Path
from bridge23 import Paths
from route22 import load,pack
from data23 import TRAIN
import fresh22 as f
from load_sets import norm
from emit22 import emit

METHODS=["similar","words","semantic","bridge"]
COLS=["proposals","supported_edge","forward","reverse","absent_title_edge",
      "missing_doc_restored","restored_edge","strongest_seed","cosine_seed","uniform_expected",
      "any_seed","restored_forward","restored_reverse","no_title_restored",
      "in_final","correct_edge_in_final","both_in_final"]

def main():
    docs,qs,info,G,sizes,D,Q,B,idf=load()
    index=Paths(docs,G,D)
    traced=[]
    for i,query in enumerate(qs):
        di={}
        pools,_,seeds=index.search(query["question"],Q[i]@D.T,B[i],idf,trace=di)
        traced.append((set(pools["old"]),seeds,di))
    # No decomposition, answer or support labels in any preceding call to search.
    part=info["partition"]
    z=np.load(Path(__file__).parent/"results23"/"study23.npz")
    sl=slice(0,1411) if part=="A" else slice(1411,2822)
    ref=json.loads(Path("ref/new23-0.json").read_text())
    assert ref["data"]==info["input_sha256"]
    f.SOURCES["musique"]=TRAIN
    wanted={r["id"] for r in qs}
    pool={f.qid(row):row for row in f.download("musique") if f.qid(row) in wanted}
    lookup={d:i for i,d in enumerate(docs)}
    result=np.zeros((len(qs),len(METHODS),len(COLS)),dtype=float)
    n_edges=0
    resolved=0
    for i,q in enumerate(qs):
        old,seeds,tr=traced[i]
        row=pool[q["id"]]
        local={p["idx"]:lookup[norm(p["title"])+"\n"+norm(p["paragraph_text"])] for p in row["paragraphs"]}
        steps=row["question_decomposition"]
        nodes=[local[s["paragraph_support_idx"]] for s in steps]
        gold={g[0] for g in q["support"]}
        assert set(nodes)==gold
        deps=set()
        for k,r in enumerate(steps):
            for m in set(map(int,re.findall(r"#([1-4])(?!\d)",r["question"]))):
                if 1<=m<=k:deps.add((nodes[m-1],nodes[k]))
        n_edges+=len(deps)
        resolved+=int(len(deps)>=len(steps)-1)
        def linked(a,b):
            return int((a,b) in deps or (b,a) in deps)
        final=ref["ids"][i]
        selected=set(final[:pack(final,sizes)[0]])
        for j,key in enumerate(METHODS):
            for dst,src,cos in tr[key]:
                forward=int((src,dst) in deps)
                reverse=int((dst,src) in deps)
                ok=linked(src,dst)
                no_title=ok and dst not in G.edges[src]
                recovered=int(dst in gold and dst not in old)
                possible=sum(linked(t,dst) for t in seeds)
                in_final=int(key=="similar" and recovered and dst in selected)
                result[i,j]+=np.array([1,ok,forward,reverse,no_title,
                       recovered,recovered*ok,recovered*linked(seeds[0],dst),recovered*linked(cos,dst),
                       recovered*possible/len(seeds),recovered*int(possible>0),recovered*forward,
                       recovered*reverse,recovered*no_title,
                       in_final,in_final*ok,in_final*ok*int(src in selected)])
    flags=z["flags"][sl]
    for j,key in enumerate(METHODS):
        p=list(z["policies"]).index(key)
        assert np.array_equal(result[:,j,5],flags[:,p,2])
    assert np.array_equal(result[:,0,14],flags[:,0,4])
    assert list(z["qid"][sl])==[hashlib.sha256(q["id"].encode()).hexdigest()[:16] for q in qs]
    print("DECOMP23",part,resolved,len(qs),n_edges)
    for k,v in zip(METHODS,result.sum(0)):
        print("LINK23",part,k,json.dumps(dict(zip(COLS,v))))
    path=Path("links"+part+".npz")
    np.savez_compressed(path,values=result,names=METHODS,columns=COLS,qid=z["qid"][sl],
                        resolved=resolved,edges=n_edges)
    emit(path)

if __name__=="__main__":
    main()
