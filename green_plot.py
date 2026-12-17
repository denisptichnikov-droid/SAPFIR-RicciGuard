"""Render recall at the fixed audit budget from the archived summary."""
import csv
from html import escape

from green_benchmark import OUT

COLS = (("ricci", "Риччи"), ("re", "RE"), ("reg", "REG"),
        ("betweenness", "Посредн."), ("entropy_last", "E, мосты в конце"))
CASES = (("bridge", "Между компонентами"), ("leaf", "Новый лист"),
         ("shortcut", "Дальний путь"), ("triangle", "Треугольник"),
         ("paired", "Две связи"), ("mixed", "Смешанный набор"))


def plot(rows):
    vals = {(r["panel"], r["case"], r["method"]): 100*float(r["recall5"])
            for r in rows if r["recall5"]}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="850" viewBox="0 0 1040 850">',
           '<title>Полнота обнаружения при проверке пяти процентов рёбер</title>',
           '<rect width="100%" height="100%" fill="#ffffff"/>']

    def label(x, y, txt, size=17, bold=False, align="start", color="#163047"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                   f'font-family="Arial, sans-serif" fill="{color}" '
                   f'font-weight="{700 if bold else 400}">{escape(txt)}</text>')

    label(32, 46, "Какую долю вставок находят методы при проверке 5% рёбер?", 26, True)
    label(32, 77, "Полнота в процентах. Чем темнее ячейка, тем больше найденных вставок.", 18)
    for p, (panel, title) in enumerate((("indexes", "Корпусные индексы · 7–8 графов"),
                                        ("musique", "MuSiQue · 91–92 графа"))):
        top = 120 + 340*p
        label(32, top, title, 21, True)
        for j, (m, head) in enumerate(COLS):
            label(337+146*j, top+35, head, 15, True, "middle")
        for i, (case, name) in enumerate(CASES):
            y = top + 50 + 41*i
            label(32, y+25, name)
            for j, (m, _) in enumerate(COLS):
                value = vals[panel, case, m]
                rgb = tuple(round(a + (b-a)*value/100) for a, b in
                            zip((242, 247, 247), (0, 68, 87)))
                bg = "#%02x%02x%02x" % rgb
                x = 266 + 146*j
                svg.append(f'<rect x="{x}" y="{y}" width="142" height="37" fill="{bg}"/>')
                label(x+71, y+25, f"{value:.1f}".replace(".", ","), 18, m=="reg",
                      "middle", "#ffffff" if value >= 55 else "#102b3c")
    label(32, 794, "RE — кривизна и потеря взаимной информации. REG добавляет отклик функции Грина.", 17)
    label(32, 821, "Посредн. — посредничество рёбер. E, мосты в конце — эвристика первого пилота.", 17)
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    with (OUT/"summary.csv").open(encoding="utf-8", newline="") as src:
        (OUT/"recall.svg").write_text(plot(csv.DictReader(src)), encoding="utf-8", newline="\n")
