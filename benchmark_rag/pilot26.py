"""Pairwise classifiers and repeated held-out decisions on frozen shortlists."""
from order26 import *
from sklearn.ensemble import HistGradientBoostingClassifier
from time import perf_counter
import sys
from paired22 import write

def pairdata(a):
    rows=[]
    for i in range(len(a["p"])):
        x=inputs(a,i)
        f=phi(x,T[:1])
        u=x["u"][T[0]]
        v=x["p"][T[0]]
        q=x["m"].sum(1)[T[0]]
        r=np.column_stack([u,u-v,v,q])
        # Include ordered endpoint features in all arms, even the no-graph control.
        rows.append(np.column_stack([f,r]).astype(np.float32))
    return np.stack(rows)

def train(folder):
    a=read(folder,"train")
    X=pairdata(a)
    label=a["gold"][:,T[0]]
    y=((label>0).all(2)&(label[:,:,0]!=label[:,:,1])).ravel()
    assert len(X)==1000 and sum(y)>500
    out={}
    for name,l in (("local",14),("cover",22),("cos",26),("shared",30),("graph",38)):
        cols=list(range(l))+list(range(38,X.shape[2]))
        m=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=8,l2_regularization=1.5,
            learning_rate=.10,min_samples_leaf=55,early_stopping=False,random_state=20261223)
        m.fit(X[:,:,cols].reshape(-1,len(cols)),y)
        out[name]=(cols,m)
    return out

def predict(a,models):
    X=pairdata(a)
    out={}
    for name,(cols,m) in models.items():
        w=m.predict_proba(X[:,:,cols].reshape(-1,len(cols)))[:,1].reshape(len(X),91)
        out[name+"_mass"]=argmax(w@U[0])
        out[name+"_max"]=argmax((w[:,:,None]*U[0][None,:,:]).max(1))
        out[name+"_clique"]=np.vstack([decide(w[j:j+32],lengths(a["sizes"][j:j+32]))
                                        for j in range(0,len(w),32)])
    return out

def evaluate(folder,tag):
    a=read(folder,tag)
    n=len(a["p"]);model=trees()
    blocks=[];caps=[]
    start=perf_counter()
    for i in range(0,n,32):
        sl=slice(i,min(n,i+32))
        X=np.array([phi(inputs(a,j)) for j in range(sl.start,sl.stop)])
        w=weights(model,X)
        results,cert=exact_results(w,lengths(a["sizes"][sl]))
        blocks.append(results);caps.extend(cert)
    out={k:np.vstack([x[k] for x in blocks]) for k in blocks[0]}
    print("ALL_TIMES",tag,perf_counter()-start)
    out.update(predict(a,train(folder)))
    out["p_only"]=argmax(a["p"])
    rows=[]
    for key,ids in out.items():
        y=assess(a,ids)
        if key=="full":
            full=y
            d=np.load(HERE/"results25"/"study25.npz")
            assert np.array_equal(a["qid"],d[tag+"_qid"])
            match=(d[tag+"_values"][:,1]==full).all(1)
            print("FROZEN_MATCH",match.sum(),n)
            assert match.all()
        rows.append(dict(tag=tag,name=key,n=n,complete=y[:,0].mean(),recall=y[:,1].mean(),
             delta=(y[:,0]-full[:,0]).mean(),wins=int((y[:,0]>full[:,0]).sum()),
             losses=int((y[:,0]<full[:,0]).sum()),same=np.all(ids==out["full"],axis=1).mean(),
             cert=np.mean(caps) if key=="projection2" else ""))
    write(Path("pilot_"+tag+".csv"),rows)
    from emit22 import emit
    emit(Path("pilot_"+tag+".csv"))

if __name__=="__main__":evaluate(Path("bank"),sys.argv[1])
