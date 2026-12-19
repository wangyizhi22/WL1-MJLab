from arena import *
import time,sys,subprocess,tkinter as tk,traceback,json
from PIL import ImageTk
brace_mode='--brace' in sys.argv
root=tk.Tk()
root.title('WL1  ·  36 台轮腿机器人  |  '+('完全后倒专项' if brace_mode else '反转起身专项'))
bg='#101b26'
mint='#69ebc7'
white='#eaf3ff'
root.configure(bg=bg)
width=min(1230,int(root.winfo_screenwidth()*.86),int((root.winfo_screenheight()-225)*1.9))
height=int(width/1.9)
root.geometry('+30+35')
root.resizable(False,False)
row=tk.Frame(root,bg=bg)
row.pack(fill='x',pady=10,padx=14)
def label(parent,text,size=11,color=white):
    return tk.Label(parent,text=text,font=('Microsoft YaHei UI',size,'bold'),fg=color,bg=bg,anchor='w')
label(row,'WL1    /    MJLab   +   PPO',15,mint).pack(side='left')
tag=label(row,'RTX 5070    ·    1,024 个并行环境',11)
tag.pack(side='right')
canvas=tk.Label(root,bg='#1b293d',bd=0)
canvas.pack(padx=14)
placeholder=ImageTk.PhotoImage(Image.new('RGB',(width,height),'#1b293d'))
canvas.config(image=placeholder)
stats=label(root,'正在读取训练轨迹…',11,mint)
stats.pack(fill='x',padx=16,pady=7)
bar=tk.Frame(root,bg=bg)
bar.pack(fill='x',padx=14,pady=(0,10))
mode=0
pause=False
pos=0
last=-1
job=None
log=None
stream=None
def view(i):
    global mode,last
    mode=i
    last=-1
    for n,button in enumerate(buttons):button.config(bg=mint if n==i else '#25384a',fg=bg if n==i else white)
def btn(text,fn):
    b=tk.Button(bar,text=text,command=fn,padx=12,pady=4,font=('Microsoft YaHei UI',10,'bold'),bd=0,bg='#25384a',fg=white,activebackground=mint)
    b.pack(side='left',padx=(0,7))
    return b
buttons=[btn(t,lambda i=i:view(i)) for i,t in enumerate(['36 台全景','6 台近景','单车跟随','后倾近景'])]
def freeze():
    global pause
    pause=not pause
    stop.config(text='继续显示' if pause else '暂停画面')
stop=btn('暂停画面',freeze)
view(0)
status=label(bar,'正在加载模型',10,'#ffcc75')
status.pack(side='right')
root.update()
arena=Arena(width,height)
folder=Path('brace/ppo' if brace_mode else 'reverse')
updates=192 if brace_mode else 320
def close():
    if stream:stream.close()
    arena.close()
    root.destroy()
root.protocol('WM_DELETE_WINDOW',close)
root.bind('<space>',lambda e:freeze())
def tick():
    global last,pos,stream
    try:
        f=folder/'view.bin'
        state=None if f.exists() and f.stat().st_size//SIZE < updates*16 and time.time()-f.stat().st_mtime<10 else 0
        total=f.stat().st_size//SIZE if f.exists() else 0
        if state not in [None,0]:
            status.config(text='训练中断')
            stats.config(text='请查看 '+str(folder)+'.log')
            pass
        elif total:
            if stream is None:stream=open(f,'rb',buffering=0)
            if not pause:
                if state is None:pos=total-1
                else:
                    pass
                    pos=(pos+1)%total
            if last!=pos:
                stream.seek(pos*SIZE)
                raw=np.frombuffer(stream.read(SIZE),dtype='<f4').copy()
                raw[6::15]+=.67
                it,s,h,falls,cross,reward=raw[:6]
                im=ImageTk.PhotoImage(arena.draw(raw,mode))
                canvas.config(image=im)
                canvas.image=im
                task='完全后倒 · 左右独立撑地' if brace_mode else '后倾与倒地 · 反转收腿'
                stats.config(text=f'第 {int(it)} / {updates} 轮    ·    {int(s)*1024:,} 步    ·    {task}    ·    平均奖励 {reward:.2f}    ·    本轮达到目标角度 {int(cross)} 次')
                last=pos
            status.config(text='画面暂停' if pause else '●  正在训练' if state is None else '训练记录回放')
    except Exception:
        Path('arena_error.log').write_text(traceback.format_exc())
        stats.config(text='画面加载异常，详情见 arena_error.log')
    root.after(22,tick)
tick()
root.mainloop()
