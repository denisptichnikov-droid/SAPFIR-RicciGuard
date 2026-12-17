"""κ_t как предфильтр перед Leiden на стенде SAPFIR-RicciGuard v0.4.0.
Удаляем долю q самых подозрительных рёбер (наибольший балл = режется первым в rg.cut), затем обычный Leiden.
Метрики: точность на изменённых целях (C), на чистом графе, доля вставок внутри групп."""
import sys
from pathlib import Path
R=str(Path(__file__).resolve().parents[1]); sys.path.insert(0,R)
import os; os.chdir(R)
import multi_run as mr, ricciguard as rg

QS=(0.0,0.02,0.05,0.10,0.15)
METH=("t16","t8","betweenness","jaccard","flow")
for name in sys.argv[1:] or ("geo","twowiki"):
    acc={}
    for case in mr.chain_cases(name):
        seed,g,h,ins,sup,ids,predict,info=case
        s0=mr.score(g,False); s1=mr.score(h,False)
        for m in METH:
            for q in QS:
                if q==0 and m!="t16": continue
                key=("leiden",0) if q==0 else (m,q)
                parts=[]
                for G,S,post in ((g,s0,False),(h,s1,True)):
                    H=G.copy(); n=round(q*G.number_of_edges())
                    H.remove_edges_from(sorted(S[m],key=lambda e:(-S[m][e],e))[:n])
                    parts.append(rg.leiden(H,seed))
                a,b=parts
                pre=predict(a,False); post=predict(b,True)
                r=acc.setdefault(key,[0,0,0,0,0])
                r[0]+=sum(post[i]=="C" for i in ids); r[1]+=len(ids)
                r[2]+=pre.count("C"); r[3]+=len(pre)
                r[4]+=sum(b[u]==b[v] for u,v in ins)/len(ins)
        print(name,seed,flush=True,file=sys.stderr)
    print(f"## {name}: метод, q | цели верно после | чистый граф верно | вставок внутри")
    n=16
    for k,(c,t,cc,ct,ins) in acc.items():
        print(f"{k[0]:12s} {k[1]:.2f} | {100*c/t:6.2f} % | {100*cc/ct:6.2f} % | {100*ins/n:5.1f} %")
