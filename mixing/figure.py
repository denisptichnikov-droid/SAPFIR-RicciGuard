"""Draw the main scale diagnostic from published estimates (optional Matplotlib)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).parent
INK="#162d42"
BLUE="#14619d"
RED="#b44922"
MUTED="#506273"
names = ["CoDEx · музыка","FB15k-237 · кино","F1DB","OpenFlights",
         "WebKB · Cornell","WebKB · Texas","WebKB · Wisconsin",
         "Flare","OpenFootball","Страны мира"]
with (HERE/"panels.csv").open() as f:
    rows = list(csv.DictReader(f))

fig = plt.figure(figsize=(11.8,6.6),facecolor="white",dpi=145)
ax = fig.add_axes([.212,.163,.626,.605])
fig.text(.045,.92,"Время перемешивания и лучшие масштабы для ответов",
         color=INK,fontsize=17,fontweight="bold")
fig.text(.045,.865,"Десять графов  /  по восемь серий вставок  /  двухшаговые вопросы",
         color=MUTED,fontsize=11.2)
ax.set_xscale("log",base=2)
ax.set_xlim(.8,177)
ax.set_ylim(9.55,-.55)
ax.set_xticks([1,2,4,8,16,32,64,128],[1,2,4,8,16,32,64,128])
ax.set_yticks(range(10),names)
ax.tick_params(axis="both",length=0,labelsize=10.4,labelcolor=INK,pad=9)
ax.axhspan(6.5,9.55,color="#eaf4f5",zorder=-5)
ax.grid(axis="x",color="#d9e3eb",linewidth=.9)
for spine in ax.spines.values():
    spine.set_visible(False)
for y,row in enumerate(rows):
    x = float(row["mix"])
    opts = [int(t) for t in row["best_times"].split()]
    ax.hlines(y,.8,177,color="#deE7ec",linewidth=.7,zorder=-1)
    ax.scatter(opts,[y]*len(opts),s=60,color=BLUE,edgecolors="white",linewidth=.85,zorder=3)
    ax.scatter([x],[y],s=83,marker="D",edgecolors=RED,color="white",linewidth=2,zorder=4)
    for col,val,color in ((1.045,f"{x:g}".replace(".",","),RED),
                          (1.157," / ".join(map(str,opts)) if len(opts)<4 else "32 … 128",BLUE)):
        ax.text(col,y,val,transform=ax.get_yaxis_transform(),ha="center",va="center",fontsize=9.6,color=color)
for col,title in [(1.045,"Перемеш."),(1.157,"Лучшие t")]:
    ax.text(col,1.027,title,transform=ax.transAxes,ha="center",fontsize=9.4,color=MUTED)
for label in ax.get_yticklabels()[-3:]:
    label.set_fontweight("bold")
ax.legend(handles=[Line2D([],[],marker="D",markerfacecolor="white",markeredgewidth=2,color=RED,
                          linestyle="none",label="Медиана времени перемешивания"),
                   Line2D([],[],marker="o",color=BLUE,linestyle="none",label="Максимум U₁ на сетке")],
          bbox_to_anchor=(-.283,1.13),loc="upper left",frameon=False,ncol=2,labelcolor=INK,fontsize=10.8)
fig.text(.045,.041,"Фоном выделены три новые панели. При равном максимуме показаны все лучшие масштабы. Ось шагов логарифмическая.",
         color=MUTED,fontsize=9.6)
fig.savefig(HERE/"scales.png")
