"""Two-page Russian briefing. Python 3, ReportLab 4.4.10, Arial or DejaVu Sans."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
R=Path(__file__).parent/'results31'
def load(s):return json.loads((R/s).read_text(encoding="utf-8"))
res=load('complete31.json')
a=res['OSU']['macro']
f=load('mixed31.json')
c=canvas.Canvas('RicciGuard31.pdf',pagesize=(595,842),invariant=True)
c.setTitle('RicciGuard 31 | Проверка поиска и ответов на многошаговые вопросы')
c.setAuthor('RicciGuard')
if Path('C:/Windows/Fonts/arial.ttf').exists():
    fonts=('C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/arialbd.ttf')
else:fonts=('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')
for key,name in zip('rb',fonts):fm.registerFont(TTFont(key,name))
ink="#122C42";soft="#465E71";teal="#006E65";pale="#E6F4F1";gold="#9B4F1E";blue="#386896";gray="#DFE7EA"
def txt(x,y,s,size=10,font="r",col=ink,right=False):
    c.setFillColor(HexColor(col));c.setFont(font,size)
    if right:c.drawRightString(x,842-y,s)
    else:c.drawString(x,842-y,s)
def block(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,842-y-h,w,h,stroke=0,fill=1)
def para(y,s,size=10,x=42,w=511,leading=14,col=soft):
    for line in simpleSplit(s,"r",size,w):
        txt(x,y,line,size,col=col);y+=leading
    return y
def pct(x):return f'{100*x:.2f}'.replace('.',',').replace('-','−')
def diff(v):
    return ('+' if v['delta']>0 else '')+pct(v['delta'])+' п.п.  ['+pct(v['lo'])+' … '+pct(v['hi'])+']'
def header(page,tag):
    txt(42,40,'RICCIGUARD    /    31',10,'b',teal)
    txt(553,40,tag+'     •     30.12.2026',9,'b',soft,True)
    block(42,54,511,1,gray)
    block(42,795,511,1,gray)
    txt(42,815,'Полный отчёт, код и результаты на GitHub',9,'b',teal)
    c.linkURL("https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/blob/research/evidence-routing/benchmark_rag/REPORT31.md",(42,20,325,41))
    txt(553,815,f'{page} / 2',9,'b',soft,True)
def title(y,s):txt(42,y,s,14,"b")
def table(y,xs,labels,rows,highlight):
    for rowid,row in enumerate([labels]+rows):
        hi=rowid==highlight
        if hi:block(42,y-15,511,22,pale)
        for j,(x,cell) in enumerate(zip(xs,row)):
            txt(x,y,cell,9.3 if rowid else 8.7,'b' if hi or not rowid else 'r',
                teal if hi else ink if rowid else soft,j!=0)
        block(42,y+6,511,.45,gray)
        y+=22
header(1,'ИТОГИ СРАВНЕНИЯ')
txt(42,91,'Полный комплект источников',25,'b')
txt(42,120,'для многошагового вопроса',25,'b')
para(146,'На 2 915 вопросах новая система обошла пять архивных вариантов поиска. Три набора имеют равный вес. В контекст допускаются до пяти документов и до 1 024 токенов с заголовками.')
txt(42,212,'76,31%',27,'b',teal)
txt(211,212,'42,31%',27,'b',blue)
txt(380,212,'+34,00 п.п.',25,'b',ink)
txt(42,230,'RicciGuard 31',10,'b',teal)
txt(211,230,'HippoRAG 2',10,'b',blue)
txt(380,230,'95% ДИ от +31,86 до +36,14',9,'r')
title(270,'Доля вопросов со всеми опорами, %')
for i,(k,name) in enumerate([('musique','MuSiQue'),('2wikimultihopqa','2Wiki'),('hotpotqa','HotpotQA')]):
    y=303+41*i
    txt(42,y+4,name,11,'b')
    for j,(m,col) in enumerate([('primary',teal),('hippo',blue)]):
        v=res['OSU'][k]['mean'][m]['complete']
        block(140,y-10+j*14,362,9,gray);block(140,y-10+j*14,362*v,9,col)
        txt(551,y-2+j*14,pct(v),10,'b',col,True)
title(441,'Качество поиска и ответов при одной модели Qwen')
methods=[('rag','Обычный RAG'),('knn','kNN'),('hybrid','Первый гибрид'),('linear','LinearRAG'),('hippo','HippoRAG 2'),('primary','RicciGuard 31')]
table(466,[50,259,333,396,460,544],['Метод','Все опоры','Recall','EM','F1','Токены'],
    [[label]+[pct(a['mean'][k][col]) for col in ['complete','recall','em','f1']]+[str(round(a['tokens'][k]))] for k,label in methods],6)
para(633,'Recall измеряет среднюю долю найденных опор. EM показывает точные совпадения ответа, F1 учитывает пересечение слов с эталоном. Все доли в процентах. Токены указаны в среднем на вопрос. Для ответа использован Qwen2.5-0.5B-Instruct, до 32 новых токенов.',9.4)
txt(42,692,'Разница по F1 с HippoRAG 2',11,'b')
txt(553,692,diff(a['vs']['hippo']['f1']),11,'b',teal,True)
para(714,'В 23,07% случаев есть и точный ответ, и все опоры. У HippoRAG 2 таких случаев 13,71%. Совпадение ответа с эталоном не показывает, как модель использовала источники.',9.3)
para(750,'Сравнение относится к указанным конфигурациям. RicciGuard 31 обучен на 4 611 отдельных вопросах из тех же наборов. Затраты на обучение и поиск различались. Интервалы рассчитаны по 10 000 парных повторов с группировкой по общим источникам.',9.3,leading=13)
c.showPage()
header(2,'ПРОВЕРКА ПЕРЕНОСА')
txt(42,92,'Что сохраняется при смене условий',23,'b')
para(120,'Граф связывает документы по упоминаниям, редким словам вне вопроса и смысловой близости. Для 16 из 64 кандидатов модель оценивает 120 пар. Из 4 368 пятёрок выбирается одна с учётом длины и взаимного дополнения источников.')
title(185,'Доля полных комплектов в трёх проверках')
table(213,[50,360,451,544],['Условие','Вопросов','Новая, %','Hippo, %'],[
['Расход не выше, чем у соперника','2 915','70,88','42,31'],
['Нет общих опор с обучением','2 672','76,85','44,44'],
['Обучение на двух других наборах','2 915','73,06','42,31']],3)
para(314,'В первой строке фиксированная выдача обрезана до фактического бюджета соперника по каждому вопросу. В последней три модели по очереди проверены на полностью исключённом из обучения наборе.',9.5)
title(375,'Что изменилось относительно нашей версии 26')
para(401,'На 4 111 дополнительных вопросах доля полных комплектов выросла с 72,49% до 76,17%. Прирост составил +3,68 п.п. [2,89 … 4,46]. После исключения целевого набора из обучения прирост составил +0,61 п.п. [−0,23 … 1,48]. Интервал включает ноль.')
title(470,'Новые вопросы в общем индексе из 26 466 документов')
table(495,[50,243,332,422,542],['Корпус','Вопросов','Версия 26','Версия 31','Разница, п.п.'],
    [[label,f"{f[t]['n']:,}".replace(',',' '),pct(f[t]['metrics']['pair26'][0]),pct(f[t]['metrics']['primary'][0]),pct(f[t]['delta']['pair26'])] for t,label in [('musique','MuSiQue'),('2wikimultihopqa','2Wiki'),('hotpotqa','HotpotQA'),('macro','Среднее')]],4)
ci=f['macro']['ci']['pair26']
para(619,'95% интервал для разницы на новом индексе составляет от '+pct(ci[0])+' до '+pct(ci[1])+' п.п. Обе версии зафиксированы заранее. HippoRAG 2 на новом индексе не запускался. Здесь у MuSiQue не было вопросов с четырьмя опорами.',9.5)
txt(42,691,'Главное ограничение проявилось на длинных цепочках',13,'b',gold)
para(717,'В исходном MuSiQue поиск собрал все источники лишь для 4 из 166 вопросов с четырьмя опорами. Уже среди 64 кандидатов все источники нашлись у 57 вопросов, среди 16 лучших у 25. Увеличение бюджета ответа не вернёт пропущенные источники.')
c.save()
