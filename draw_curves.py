"""Plot measured trade-off curves. Requires only the standard library."""
from pathlib import Path
from collections import defaultdict
import csv

OUT=Path(__file__).resolve().parent/"results"/"multiscale"


def main():
    lines=defaultdict(list)
    with (OUT/"curves.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["interpolation"]=="linear":
                lines[r["dataset"],r["method"]].append((float(r["broken_budget"]),float(r["inside"])))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="814" viewBox="0 0 1060 814">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="Arial,sans-serif" fill="#163249">',
         '<text x="50" y="37" font-size="24" font-weight="bold">Доля вставок внутри сообществ, %</text>']
    colors={"t16":"#007770","betweenness":"#b65530","t1":"#63769f","flow":"#764978"}
    for i,(m,c) in enumerate(colors.items()):
        x=55+235*i
        lab={"t16":"κ₁₆","t1":"κ₁","flow":"Поток","betweenness":"Посредничество"}[m]
        svg.append(f'<path d="M{x} 67h40" stroke="{c}" stroke-width="4"/><text x="{x+50}" y="73" font-size="17">{lab}</text>')
    for i,(ds,name) in enumerate([("twowiki","2Wiki"),("hubs","2Wiki с хабами"),("geo","География"),("hotpot","HotpotQA · 65 прямых опор")]):
        x0=82+510*(i%2)
        y0=130+320*(i//2)
        svg.append(f'<text x="{x0}" y="{y0-15}" font-size="19" font-weight="bold">{name}</text>')
        for a in range(0,101,20):
            x=x0+4.25*a
            y=y0+2.35*(100-a)
            svg.append(f'<path d="M{x0} {y}h425 M{x} {y0}v235" stroke="#d7e1e4"/>')
            svg.append(f'<text x="{x}" y="{y0+255}" text-anchor="middle" font-size="13">{a}</text>')
            svg.append(f'<text x="{x0-12}" y="{y+4}" text-anchor="end" font-size="13">{a}</text>')
        svg.append(f'<path d="M{x0+170} {y0}v235" stroke="#88929a" stroke-dasharray="4 4"/>')
        for m,c in reversed(list(colors.items())):
            xy=sorted(lines[ds,m])
            assert len(xy)==101
            pts=" ".join(f"{x0+4.25*x:.2f},{y0+2.35*(100-y):.2f}" for x,y in xy)
            svg.append(f'<polyline points="{pts}" stroke="{c}" fill="none" stroke-width="2.6"/>')
    svg.extend(['<text x="530" y="748" font-size="18" text-anchor="middle">Допустимая доля разорванных опор, %</text>',
                '<text x="530" y="782" font-size="14" text-anchor="middle">Ниже лучше. Между достижимыми точками использована линейная интерполяция. Пунктир отмечает 40%.</text>',
                '</g></svg>'])
    (OUT/"curves.svg").write_text("\n".join(svg)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    main()
