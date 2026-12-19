"""Generate a standalone SVG from the published two-way sweep and recovery test."""
import csv
from pathlib import Path
def read(name):
    with open('tires/'+name+'.csv') as f:
        return list(csv.DictReader(f))
sweep=read('sweep')
catch=read('catch')
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 510" width="1040" height="510" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><rect width="1040" height="510" fill="#101e2e" rx="14"/>']
def text(x,y,s,k=16,c='#dce9f2',anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{k}" fill="{c}" text-anchor="{anchor}">{s}</text>')
def line(x,y,X,Y,c='#31445a',w=1):
    svg.append(f'<path d="M{x},{y} L{X},{Y}" stroke="{c}" stroke-width="{w}"/>')
text(32,43,'WL1   /   换轮后，两种后倒工况的表现',26)
cols=['#62e7ca','#ffb568']
for j,label in enumerate(['基准接触  μ = 0.92','软接触  μ = 1.40']):
    line(565+j*227,36,590+j*227,36,cols[j],4)
    text(600+j*227,42,label,16,cols[j])
for p in (0,1):
    left=76+p*512
    text(left-35,101,['后倾 42° 时立即介入','完全后倒并静止后再动作'][p],22)
    text(left-35,133,['每组 50 次的站稳次数，越高越好','128 条指令中的最小偏角，越低越好'][p],15,'#a6bdd0')
    for j in range(6):
        y=398-j*46
        line(left,y,left+398,y)
        text(left-10,y+6,str(j*10) if p==0 else str(90+5*j)+'°',15,anchor='end')
    for j in range(2):
        rows=[r for r in (sweep if p else catch) if float(r['mu'])==[.92,1.4][j] and int(r['compliant'])==j and (p or r['initial_deg']=='42')]
        last=None
        for r in rows:
            d=int(r['diameter_mm'])
            x=left+398*(d-44)/(46 if p else 26)
            y=398-46*((float(r['min_tilt_deg'])-90)/5 if p else int(r['passed'])/10)
            if last:line(*last,x,y,cols[j],3)
            svg.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{cols[j]}"/>')
            if j==0:text(x,426,str(d),15,anchor='middle')
            last=x,y
    text(left+199,458,'轮胎外径（mm）',16,anchor='middle')
text(520,490,'MuJoCo 仿真   ·   轮重按外径同比例变化   ·   右图所有测试均未进入 40° 接管区',15,'#a6bdd0','middle')
svg.append('</svg>')
Path('../docs/tires.svg').write_text('\n'.join(svg),encoding='utf-8')
