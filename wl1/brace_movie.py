"""Regenerate the lab comparison. All positions are native MuJoCo rollouts."""
from brace_test import *
from PIL import Image,ImageDraw,ImageFont
import subprocess
import mujoco as mj
def make():
    dest=Path('../docs')
    dest.mkdir(exist_ok=True)
    archive=np.load(outdir/'deep.npz')
    plan=archive['plans'].reshape(-1,24,4)[31428:31429].copy()
    # Clip the same absolute leg targets into the stock search's buffered limits.
    l,h=ranges['deep']
    goals=(l+h)/2+plan[:,:,2:]*((h-l)/2-.025)
    clipped=plan.copy()
    clipped[:,:,2:]=np.clip((goals-(LOW+HIGH)/2)/((HIGH-LOW)/2-.025),-1,1)
    trajectories=[]
    for name,p in [('stock',clipped),('deep',plan)]:
        path=outdir/(name+'_example.npz')
        r=test(name,p,40,save=path)
        print(name,r,flush=True)
        trajectories.append(np.load(path)['states'][:,0])
    model=mj.MjModel.from_xml_string(scene(0,True))
    data=mj.MjData(model)
    camera=mj.MjvCamera();mj.mjv_defaultCamera(camera)
    camera.azimuth=98;camera.elevation=-11;camera.distance=.257
    fonts={i:ImageFont.truetype('msyhbd.ttc' if i>=23 else 'msyh.ttc',i) for i in [17,19,21,23,26,32]}
    mint='#5fe3ca';amber='#ffba6a';light='#e6eff8';gray='#9eb4ce';red='#ff9187'
    video=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','25','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'WL1-Brace.mp4')],stdin=subprocess.PIPE)
    def label(x,y,s,k=21,c=light):
        draw.text((x,y),s,font=fonts[k],fill=c)
    with mj.Renderer(model,344,614) as rend:
        for t in range(530):
            slow=132<=t<=224 or 32<=t<=60
            if not slow and t%4 and t!=529:continue
            im=Image.new('RGB',(1280,720),'#091827')
            draw=ImageDraw.Draw(im)
            label(24,14,'WL1   /   后倒静止后，能靠折腿撑起来吗？',32)
            label(934,22,f'仿真  {(t+1)*.01:.2f} s    ·    '+('4 倍慢放' if slow else '实时速度'),21,gray)
            for i,tr in enumerate(trajectories):
                x=19+i*630
                color=amber if i else mint
                label(x+3,71,['原行程   /   目标角限幅','反事实对照   /   允许零件相互穿透'][i],23,color)
                s=tr[t]
                data.qpos[:]=s[1:16];data.qvel[:]=s[16:]
                mj.mj_forward(model,data)
                camera.lookat[:]=[s[1]+.019,s[2],.046]
                rend.update_scene(data,camera=camera)
                im.paste(Image.fromarray(rend.render()),(x,112))
                deg=np.rad2deg(T+s[8])
                p=np.rad2deg(tilt(tr[:t+1]))
                label(x+4,468,f'偏离直立  {p[-1]:5.1f}°',21)
                label(x+215,468,f'驱动杆  {deg:+5.1f}°',21,red if deg<2 else light)
                label(x+424,468,f'质心  {data.subtree_com[1,2]*1000:.1f} mm',21)
                draw.rounded_rectangle((x,511,x+614,608),radius=7,fill='#13293e')
                label(x+15,519,'驱动杆角度   /   蓝绿色区域为正常工作范围',17,gray)
                def sx(d):return x+28+(d+30)*5.25
                draw.line((sx(-30),561,sx(75),561),fill='#536982',width=6)
                draw.line((sx(11.19),561,sx(60),561),fill=mint,width=6)
                draw.line((sx(-30),561,sx(1),561),fill=red,width=6)
                for v in [-25,0,11,60,75]:label(sx(v)-12,574,str(v)+'°',17,gray)
                draw.ellipse((sx(deg)-8,553,sx(deg)+8,569),fill=light,outline='#091827',width=2)
            label(24,624,'右侧超出原板限位，连杆实体会干涉。即使仿真站稳，也不能在原车执行。',23,red)
            note='两侧从同一后倒静止状态出发，前段轮指令相同。'
            if t>=40:note='右侧向内折腿，轮轴往机身靠近。驱动杆经过 1° 时，两根连杆已重叠。'
            if t>=165:note='右侧借回摆反转追轮，进入 40° 以内后切到平衡策略。左侧仍由机壳支撑。'
            if t>=260:note='最终结果     左侧未起身     /     右侧只在忽略内部干涉的模型里站稳。'
            label(24,669,note,21,light)
            if t==192:im.save(dest/'WL1-Brace.png')
            for _ in range(28 if t==0 else 55 if t==529 else 1):video.stdin.write(im.tobytes())
    video.stdin.close()
    assert video.wait()==0
if __name__=='__main__':make()
