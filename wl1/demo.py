from arena import Arena,SIZE
from PIL import Image,ImageDraw,ImageFont
import subprocess,mujoco as mj
W,H=1080,608
def output(file):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-c:v','libx264','-threads','3','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart','../docs/'+file],stdin=subprocess.PIPE)
font=ImageFont.truetype('msyhbd.ttc',24)
note=ImageFont.truetype('msyh.ttc',20)
def write(p,im,title,subtitle,top):
    draw=ImageDraw.Draw(im)
    draw.rectangle([0,0,W,57],fill='#102234')
    draw.text((24,10),title,font=font,fill='#62e7c8')
    draw.text((W-24,27),top,font=note,fill='#ebf2fa',anchor='rm')
    draw.rectangle([0,H-50,W,H],fill='#102234')
    draw.text((24,H-41),subtitle,font=note,fill='#ebf2fa')
    p.stdin.write(im.tobytes())
def end(p):
    p.stdin.close()
    assert p.wait()==0
from guard_check import support,hold,rest
from skills import *
from pathlib import Path
root=Path('blind_20261219_113157')
actor=Actor().load(root/'actor_192.pt')
p=output('WL1-Blind.mp4')
arena=Arena(W,H)
data=np.load(root/'sample.npz')['frames']
for mode,start in [(0,0),(1,90),(3,180)]:
    for raw in data[start:start+90]:
        it,s,h,falls,cross,r=raw[:6]
        scene_name='平地跳跃' if not h else ('上' if h>0 else '下')+f'三级  ·  {abs(int(h))} mm / 级'
        write(p,arena.draw(raw,mode),'WL1   /   '+['36 台全景','6 台近景','跟随','台阶特写'][mode],f'第 {int(it)} 轮      总步数 {int(s)*1024:,}      {scene_name}      平均奖励 {r:.2f}      本轮累计摔倒 {int(falls)} 次','RTX 5070    ·    1,024 环境训练记录')
arena.close()
cam=mj.MjvCamera()
mj.mjv_defaultCamera(cam)
wave=np.load('leap.npy')
for i,(mm,depth,duration,title) in enumerate([(10,.17,345,'盲上三级   /   每级 10 mm'),(-35,.26,385,'盲下三级   /   每级 35 mm'),(0,.22,195,'小跳   /   起跳段 4 倍慢放'),(0,.22,520,'加装后撑的假设方案   /   后倾扶正')]):
    factory=support if i==3 else scene
    kw={} if i==3 else dict(depth=depth)
    b=Batch(1,mm*.001,factory=factory,threads=0,**kw)
    b.reset(np.ones(1,bool),np.array([-.13 if i==3 else .032]))
    m=mj.MjModel.from_xml_string(factory(mm*.001,True,**kw))
    d=mj.MjData(m)
    cam.elevation=[-14,-17,-6,-10][i]
    cam.azimuth=[112,115,95,108][i]
    cam.distance=[.39,.43,.28,.36][i]
    peak=0
    with mj.Renderer(m,540,960) as rend:
        for t in range(duration):
            if i<2:u=act(actor,b,.423,-.32)
            elif i==2:u=act(actor,b,h=-.34 if 18<=t<65 else wave[t-65] if 65<=t<88 else 0.)
            else:u=rest(b) if t<195 else hold(actor,b)
            b.advance(u)
            if t%4 and not (i==2 and 60<=t<105):continue
            d.qpos[:]=b.s[0,1:16]
            d.qvel[:]=b.s[0,16:]
            mj.mj_forward(m,d)
            z=d.qpos[2]-.016 if i<2 else .055
            cam.lookat[:]=[d.qpos[0]+(.04 if mm else 0),d.qpos[1],z]
            rend.update_scene(d,camera=cam)
            pic=Image.fromarray(rend.render()).resize((W,H))
            if i==2 and t>=65:peak=max(peak,b.clear[0]*1000)
            tip='无台阶位置或高度输入' if i<2 else f'双轮净空峰值  {peak:.1f} mm' if i==2 else '有后撑，未完全倒地'
            write(p,pic,'WL1 V1.2   /   '+title,f'时间  {b.s[0,0]:.2f} s        车速  {b.s[0,16]:+.2f} m/s        俯仰  {np.degrees(angle(b.s)[0]):+.1f}°        {tip}','MuJoCo   ·   第 192 轮策略仿真')
    print(i,b.s[0,[1,3,16]],angle(b.s),peak,flush=True)
    b.close()
end(p)
