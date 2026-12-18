"""Optional chart, requires Matplotlib. Reads only published summary tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
with (root/"stress_results.csv").open(encoding="utf-8") as file:
    rows = {(r["group"],r["scenario"],r["method"]):float(r["second_u1"]) for r in csv.DictReader(file)}
pools = ["jupyter","periodic","penguins","congress","fresh4"]
labels = ["Jupyter","Элементы","Penguins","Конгресс США","Среднее"]
style = [("sum_tv4","TV, 4 шага","#146d99","o"),("learned","Обученный гибрид","#bc5628","s"),
         ("masked","Диффузия без спорных рёбер","#07806c","D")]
ink = "#172f46"
muted = "#50647a"
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":True})
fig,axes = plt.subplots(1,2,figsize=(13.2,6.6),dpi=150)
fig.subplots_adjust(left=.135,bottom=.18,right=.972,top=.725,wspace=.115)
fig.text(.032,.917,"Как меняется результат при взаимной подмене",fontsize=21,weight="bold",color=ink)
fig.text(.033,.86,"Второе ребро пути   /   4 источника   /   32 серии по 12 конфликтов на источник в каждом режиме",fontsize=12,color=muted)
for i,(ax,sc,caption) in enumerate(zip(axes,("original","reciprocal"),("Обычная вставка","Взаимная вставка"))):
    ax.set_xlim(-80,100)
    ax.set_ylim(-.6,4.7)
    ax.set_title(caption,loc="left",pad=12,color=ink,weight="bold",fontsize=14)
    ax.axhspan(-.5,.5,color="#eef3f6")
    ax.axvline(0,color="#8294a8",lw=1.1)
    ax.set_xticks([-75,-50,-25,0,25,50,75,100])
    for y in (.5,1.5,2.5,3.5):
        ax.axhline(y,color="#dfe7ed",lw=.8)
    ax.grid(axis="x",lw=.6,color="#e1e9ee")
    ax.set_axisbelow(True)
    ax.set_yticks(range(4,-1,-1),labels if not i else [""]*5,fontsize=11,color=ink)
    ax.tick_params(length=0,pad=8)
    ax.tick_params(axis="x",labelsize=10,colors=muted)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for j,(m,label,color,marker) in enumerate(style):
        for y,g in zip(range(4,-1,-1),pools):
            val = rows[g,sc,m]
            pos = y+.235*(1-j)
            ax.plot([0,val],[pos,pos],color=color,lw=1.9,alpha=.72)
            ax.scatter(val,pos,c=color,marker=marker,s=32,zorder=3)
            lab = f"{val:.1f}".replace(".",",").replace("-","−")
            ax.text(val+(3 if val>=0 else -3),pos,lab,color=color,va="center",
                    ha="left" if val>=0 else "right",weight="bold" if y==0 else "normal",fontsize=9)
fig.legend([Line2D([],[],color=c,marker=m,lw=1.6) for _,_,c,m in style],
           [l for _,l,_,_ in style],loc="upper center",bbox_to_anchor=(.51,.116),
           ncol=3,frameon=False,labelcolor=ink,fontsize=11)
fig.text(.5,.022,"U₁ = 100 × (верные − ошибки) / все конфликты. Отказ даёт 0. Состав целей в двух режимах может различаться.",
         ha="center",fontsize=10,color=muted)
fig.savefig(root/"transfer.png",facecolor="white")
