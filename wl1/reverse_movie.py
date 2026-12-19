"""Side-by-side rollouts, with data measured from the MuJoCo state, 25 fps."""
from reverse_ppo import *
from PIL import Image,ImageDraw,ImageFont
import subprocess
W,H=1280,720
fonts={k:ImageFont.truetype('msyhbd.ttc' if k>=22 else 'msyh.ttc',k) for k in [18,20,22,26,30]}
teal='#6deed5';white='#eaf1ff';orange='#ffbf76'
def txt(x,y,s,k=20,color=white):
    draw.text((x,y),s,font=fonts[k],fill=color)
movie=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','25','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','../docs/WL1-Reverse.mp4'],stdin=subprocess.PIPE)
m=mj.MjModel.from_xml_string(scene(0,True));d=mj.MjData(m)
cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
cam.azimuth=105;cam.elevation=-12;cam.distance=.275
a=Actor().load('stairs.pt');pi=policy(out/'kick_064.pt')
with mj.Renderer(m,384,624) as rend:
    for sc in range(3):
        title=['后倒静止  /  增大电机扭矩','后倾 40°  /  原策略与新策略','后倾 40°  /  晚 20 毫秒再反转'][sc]
        labels=[['原模型  ·  全力反转','假设堵转扭矩 ×4  ·  全力反转'],['原平衡策略','反转 + 收腿  ·  PPO 第 64 轮'],['新策略  ·  前 20 ms 零轮指令','新策略  ·  立即介入']][sc]
        desc=['轮子转动，机身仍由外壳支撑。两侧均反转 1 秒，随后将轮指令归零。','右侧先反转收腿，再交回平衡策略。比较最后一秒是否稳定。','左侧晚了两个控制周期。两侧使用同一份权重，起点、轮胎和电机参数相同。'][sc]
        if sc==0:bs=[settled(k) for k in (1,4)]
        else:
            bs=[Batch(1,threads=0,factory=scene) for _ in range(2)]
            for b in bs:
                b.reset(np.ones(1,bool),np.deg2rad([-40.]))
                b.s[:,20]=-.5
        controllers=[Catch(pi,1),Catch(pi,1)]
        start=[b.s[0,1] for b in bs]
        traj=[[],[]];fail=[False,False]
        for t in range(210 if not sc else 380):
            actions=[]
            for i,b in enumerate(bs):
                if sc==0:u=ucmd(b,-1 if t<100 else 0,0.)
                elif i==0 and sc==1:u=act(a,b)
                elif i==0 and sc==2 and t<2:u=ucmd(b,0.,0.)
                else:u=controllers[i].step(a,b)
                b.advance(u)
                actions.append(u[0,0]/.04)
                fail[i]|=bool(limit(b.s)[0])
                traj[i].append(np.degrees(tilt(b.s)[0]))
            if t%4 and not (t<50 if sc else t<26):continue
            im=Image.new('RGB',(W,H),'#0d1c2b');draw=ImageDraw.Draw(im)
            txt(20,11,'WL1    /    '+title,30,white)
            txt(960,20,'MuJoCo   ·   原版结构仿真',22,teal)
            for i,b in enumerate(bs):
                x=10+636*i
                col=orange if not i else teal
                txt(x+12,62,labels[i],22,col)
                d.qpos[:]=b.s[0,1:16];d.qvel[:]=b.s[0,16:];mj.mj_forward(m,d)
                cam.lookat[:]=[d.qpos[0]+(.016 if traj[i][-1]>65 else 0),d.qpos[1],.048 if sc else .036]
                if not sc:cam.distance=.225
                else:cam.distance=.298
                rend.update_scene(d,camera=cam)
                im.paste(Image.fromarray(rend.render()),(x,102))
                txt(x+12,496,f'偏离直立  {traj[i][-1]:.1f}°     轮速  {b.s[0,24]*30/np.pi:+.0f} rpm     位移  {(b.s[0,1]-start[i])*1000:+.0f} mm',20)
                draw.rectangle([x+12,535,x+610,598],fill='#162c41')
                for y in (545,590):draw.line((x+13,y,x+610,y),fill='#395469')
                pts=[(x+13+j*595/(210 if not sc else 380),590-v*.45) for j,v in enumerate(traj[i])]
                if len(pts)>1:draw.line(pts,fill=col,width=3)
                txt(x+12,607,'倾角曲线    '+('已越行程' if fail[i] else '轮指令 '+f'{actions[i]*100:+.0f}%'),18,col)
            txt(20,659,desc,20)
            txt(1008,657,f'{(t+1)*.01:4.2f} s    '+('4 倍慢放' if (t<50 if sc else t<26) else '仿真实时'),20,teal)
            if sc==1 and t==100:im.save('../docs/WL1-Reverse.png')
            if not t:
                for k in range(15):movie.stdin.write(im.tobytes())
            movie.stdin.write(im.tobytes())
        for k in range(30):movie.stdin.write(im.tobytes())
        print(sc,[round(t[-1],2) for t in traj],fail,flush=True)
        for b in bs:b.close()
movie.stdin.close()
assert movie.wait()==0
