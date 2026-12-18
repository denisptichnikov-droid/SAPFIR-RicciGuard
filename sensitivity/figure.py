"""Render the two panels in the report. Optional dependency: Matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent

def read(name):
    with (root/name).open(newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))

short=read("queries/summary.csv")
times=(1,2,4,8,12,16,24,32,48,64,96,128)
late=read("queries/long.csv")
def series(group):
    values={r["method"]:float(r["u1"]) for r in short if r["mode"]=="paired" and r["group"]==group}
    values.update({"route_t"+r["t"]:float(r["u1"]) for r in late if r["group"]==group and r["kind"]=="w1"})
    return [values["route_t"+str(t)] for t in times]

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.2,"text.color":"#162A3D",
                     "axes.labelcolor":"#3E5366","xtick.color":"#3E5366","ytick.color":"#3E5366"})
fig,axes=plt.subplots(1,2,figsize=(14.5,5.9))
fig.subplots_adjust(left=.06,right=.978,bottom=.22,top=.75,wspace=.21)
fig.text(.032,.916,"RicciGuard   /   Масштаб блуждания и качество решения",fontsize=19,weight="bold")
fig.text(.033,.858,"Две разные задачи. По вертикали слева — баллы U1, справа — доля совместных успехов.",fontsize=11,color="#3E5366")
for ax in axes:
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BDCCD7")
    ax.grid(axis="y",color="#E0E7ED")
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.set_xlabel("Шагов ленивого блуждания",labelpad=9)
a,b=axes
a.set_title("Выбор ответа   ·   12 вставок",loc="left",pad=14,weight="bold",fontsize=13)
a.set_ylim(2,32)
a.set_ylabel("Верные минус ошибочные на 100 целей")
a.set_xticks(range(len(times)),times)
a.axvspan(7.5,11.3,color="#EFF4F7")
a.set_xlim(-.3,11.3)
a.text(9.4,29.8,"Доп. проверка",ha="center",color="#647B8B",fontsize=9)
for group,label,color,marker in [("development","4 графа разработки","#C05A20","s"),
                                 ("webkb","3 графа WebKB","#64779A","^"),
                                 ("five_families","5 семейств","#00756B","o")]:
    a.plot(range(len(times)),series(group),label=label,color=color,marker=marker,lw=2.2,ms=5)
a.annotate("25,21",xy=(10,series("five_families")[10]),xytext=(10,19.5),ha="center",color="#00665F",weight="bold",
           arrowprops=dict(arrowstyle="-",color="#00756B",lw=1))
a.legend(loc="lower center",ncol=3,fontsize=9,frameon=False,handlelength=1.6,columnspacing=1.2)
b.set_title("Опорные статьи   ·   MultiHop-RAG",loc="left",pad=14,weight="bold",fontsize=13)
b.set_ylabel("Сохранена пара и отделена вставка, %")
data=read("docs/late.csv")
mt=[16,32,64,96,128]
b.set_xticks(mt)
b.set_xlim(11,134)
b.set_ylim(0,24)
for method,lab,color,shape in [("fixed","Разрез при K Leiden","#00756B","o"),("filter","Фильтр + Leiden","#C05A20","s")]:
    y=[float(r["joint"]) for r in data if r["view"]=="top10" and r["method"]==method]
    b.plot(mt,y,marker=shape,lw=2.3,color=color,label=lab,ms=5)
baseline=next(float(r["joint_pct"]) for r in read("docs/mean.csv") if r["view"]=="top10" and r["method"]=="leiden")
b.axhline(baseline,linestyle="--",color="#64779A",lw=1.7,label="Leiden")
b.legend(loc="upper center",ncol=3,fontsize=9,frameon=False,handlelength=1.7,columnspacing=1.1)
fig.text(.034,.06,"Время t показано по проверенным значениям. Справа — 220 вопросов, поиск TF–IDF, среднее по пяти плотностям. Ответы LLM не оценивались.",fontsize=10,color="#506376")
fig.savefig(root/"scales.png",dpi=150)
