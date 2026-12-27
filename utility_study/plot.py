"""Generate the figure from paired differences in the two published studies."""
import argparse
from html import escape
from pathlib import Path

from drift_study import lock
from . import table

FILE = Path(__file__).with_name("effects.svg")
INK, GRAY, LINE = "#102f45","#4a6575","#d8e3e9"
TEAL, ORANGE, BLUE = "#00766d","#b84a1a","#275aab"
NAMES = ("Food-101","EMNIST","Деванагари","Kuzushiji-49","GPU · Food-101","GPU · EMNIST")


def render():
    data = table.records()
    panels = [data[k] for k in table.KEYS]
    follow = lock.read(table.BASE/"extension_results"/"report.json")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="780" '
             'viewBox="0 0 1240 780" role="img" aria-labelledby="title description">',
             '<title id="title">Выбор коррекции и оплата проб</title>',
             '<desc id="description">Разности полезности в процентных пунктах. '
             'Преимущество перед постоянными действиями в симуляциях воспроизвелось. '
             'Преимущество от дешёвых проб на новой части Kuzushiji-49 не подтвердилось.</desc>',
             '<rect width="1240" height="780" fill="white"/>',
             '<g font-family="Arial, Helvetica, sans-serif">']
    def label(x,y,s,size=16,color=INK,bold=False,anchor="start"):
        parts.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                     f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(s))}</text>')
    def line(x1,y1,x2,y2,c=LINE,w=1):
        parts.append(f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" stroke="{c}" stroke-width="{w}"/>')
    def fmt(x,n):
        return f"{x:+.{n}f}".replace("-", "−").replace(".", ",") if x else "0"
    def dot(x,y,c):
        if c==ORANGE:
            parts.append(f'<rect x="{x-5:.2f}" y="{y-5}" width="10" height="10" fill="{c}"/>')
        else:
            parts.append(f'<circle cx="{x:.2f}" cy="{y}" r="5.5" fill="{c}"/>')
    def grid(fn,ticks,top,bottom,n):
        for v in ticks:
            x = fn(v)
            line(x,top,x,bottom,GRAY if not v else LINE,1.6 if not v else 1)
            label(x,bottom+23,fmt(v,n),15,GRAY,anchor="middle")
    def draw(row,y,fn,c,at,n):
        left,right = [fn(v) for v in row["ci95_pp"]]
        line(left,y,right,y,c,2)
        for x in (left,right):
            line(x,y-4,x,y+4,c,1.5)
        dot(fn(row["utility_pp"]),y,c)
        label(at,y+5,fmt(row["utility_pp"],n),16,c,True,"end")

    label(32,45,"Что даёт выбор коррекции и сколько приносят пробы",32,bold=True)
    label(32,77,"Изменение полезности в процентных пунктах. Правее нуля — выигрыш у указанного конкурента.",18,GRAY)
    line(32,100,1208,100,INK,2)
    label(32,137,"А    Выбор действия при цене 1",22,bold=True)
    label(665,137,"Б    Добавочный эффект при цене 1/16",22,bold=True)
    dot(40,166,TEAL)
    label(55,172,"против full",16)
    dot(192,166,ORANGE)
    label(207,172,"против context",16)
    dot(673,166,BLUE)
    label(687,172,"против той же модели без проб",16)
    label(1207,172,"Проб",16,GRAY,True,"end")
    parts.append('<rect x="22" y="411" width="1196" height="108" rx="4" fill="#f3f7fa"/>')
    line(636,119,636,552)
    def fixed(v):
        return 247+77*v
    def cheap(v):
        return 808+740*v
    grid(fixed,(-.5,0,1,2,3),193,520,1)
    grid(cheap,(-.1,0,.1,.2,.3),193,520,1)
    for i,(name,p) in enumerate(zip(NAMES,panels,strict=True)):
        y = 221+54*i
        label(32,y+5,name,17,bold=True)
        for k,dy,c in (("full",-10,TEAL),("context",10,ORANGE)):
            draw(p["contrasts"][k],y+dy,fixed,c,608,2)
        draw(p["prices"][1]["contrasts"]["b0"],y,cheap,BLUE,1132,3)
        label(1206,y+5,p["summary"]["active1"]["probes"],17,GRAY,True,"end")

    line(32,569,1208,569,INK,1.5)
    label(32,603,"В    Kuzushiji-49  /  Повтор на 30 720 новых изображениях",22,bold=True)
    label(32,637,"При цене 1 против full",17)
    draw(follow["prices"][3]["contrasts"]["full"],631,fixed,TEAL,608,2)
    label(638,637,"λ = 1/16",16,GRAY)
    draw(follow["prices"][1]["contrasts"]["b0"],631,cheap,BLUE,1132,3)
    label(1206,636,follow["summary"]["active1"]["probes"],17,GRAY,True,"end")
    line(fixed(0),617,fixed(0),647,GRAY,1.6)
    line(cheap(0),617,cheap(0),647,GRAY,1.6)
    label(32,673,"При цене 1 выигрыш к одному порогу составил "+fmt(follow["prices"][3]["contrasts"]
          ["stump"]["utility_pp"],3)+" п.п., к гребневой регрессии "+
          fmt(follow["prices"][3]["contrasts"]["ridge"]["utility_pp"],3)+" п.п. Оба интервала включают ноль.",17)
    line(32,695,1208,695)
    label(32,723,"Отрезки показывают 95% парные интервалы по окнам внутри подгонок (А, Б) и по повторам целиком (В).",16,GRAY)
    label(32,750,"У панелей разные шкалы. Вверху по 80 окон на поток, внизу 480. На GPU оплаченные пробы подсчитаны по записям.",16,GRAY)
    return "\n".join(parts+["</g>","</svg>",""])


def verify(write=False):
    figure = render()
    if write:
        FILE.write_text(figure,encoding="utf-8",newline="\n")
    return FILE.read_text(encoding="utf-8")==figure


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    if not verify(cli.parse_args().write):
        raise SystemExit("Figure mismatch")
