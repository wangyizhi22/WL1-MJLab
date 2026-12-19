"""Read only the 36 sampled MJLab qpos arrays. No second physics loop."""
import numpy as np
import mujoco as mj
from PIL import Image
from v12 import scene,ET,vec
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
SIZE=(36*15+6)*4
class Arena:
    def __init__(self,width=1120,height=590):
        vis=scene(0,True)
        if all(Path(f'CAD/lite{i:02}.stl').exists() for i in range(1,9)):vis=vis.replace('CAD/','CAD/lite')
        r=ET.fromstring(vis)
        r.find('visual/global').set('offwidth',str(width))
        r.find('visual/global').set('offheight',str(height))
        ET.SubElement(r.find('visual'),'quality',offsamples='2',shadowsize='2048')
        w=r.find('worldbody')
        w.find('geom').set('pos','0 0 -.35')
        # A deck per bank, with positions adjusted to current riser height.
        for bank in range(3):
            for j in range(4):
                for k in range(2):
                    ET.SubElement(w,'geom',type='box',name=f'b{bank}_{j}_{k}',size='.1 .1 .1',rgba=('.17 .245 .32 1' if j%2==0 else '.235 .32 .39 1') if k==0 else '.96 .52 .17 1')
            for j in range(4):
                for lane in range(11):
                    ET.SubElement(w,'geom',type='box',name=f'l{bank}_{j}_{lane}',size='.01 .001 .0005',rgba='.35 .46 .56 1')
        self.m=mj.MjModel.from_xml_string(ET.tostring(r,encoding='unicode'))
        self.d=mj.MjData(self.m)
        self.cam=mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.r=mj.Renderer(self.m,height,width,max_geom=3800)
        self.opt=mj.MjvOption()
        self.pert=mj.MjvPerturb()
        self.last=None
    def deck(self,h):
        for bank in range(3):
            for j,(a,b) in enumerate([(-.16,.33),(.33,.55),(.55,.77),(.77,1.91)]):
                x=bank*2.09
                for k in range(2):
                    g=self.m.geom(f'b{bank}_{j}_{k}')
                    g.pos[:]=[x+((a+b)/2 if k==0 else a+.004),0,h*j-(.125 if k==0 else .008)]
                    g.size[:]=[(b-a)/2 if k==0 else .004,1.44,.125 if k==0 else .009]
                for lane in range(11):
                    g=self.m.geom(f'l{bank}_{j}_{lane}')
                    g.pos[:]=[x+(a+b)/2,(lane-5)*.24,h*j+.0001]
                    g.size[0]=(b-a)/2-.005
        mj.mj_resetData(self.m,self.d)
        self.last=h
    def draw(self,raw,mode=0):
        h=raw[2]/1000.
        if self.last!=h:self.deck(h)
        q=raw[6:].reshape(36,15)
        m,d,cam=self.m,self.d,self.cam
        cam.azimuth=[93,105,120,92][mode]
        cam.elevation=[-63,-40,-18,-29][mode]
        cam.distance=[4.79,1.88,.405,1.10][mode]
        cam.lookat[:]=[2.92,-.06,0] if mode==0 else ([.8,-.04,.04] if mode==1 else [*q[5,:2],q[5,2]-.021] if mode==2 else [.56,.03,.05])
        rows=range(36) if mode==0 else (range(6) if mode==1 else range(12) if mode!=2 else [5])
        scn=self.r.scene
        for j,i in enumerate(rows):
            d.qpos[:]=q[i]
            d.qpos[0]+=2.09*(i//12)
            d.qpos[1]+=((i%6-2.5 if mode==1 else i%12-5.5))*.24 if mode!=2 else 0
            mj.mj_forward(m,d)
            if not j:
                end=m.body_geomnum[0]
                d.geom_xpos[:end]=m.geom_pos[:end]
                self.r.update_scene(d,camera=cam)
            else:mj.mjv_addGeoms(m,d,self.opt,self.pert,mj.mjtCatBit.mjCAT_DYNAMIC,scn)
        scn.flags[mj.mjtRndFlag.mjRND_SHADOW]=False
        return Image.fromarray(self.r.render())
    def close(self):
        self.r.close()
if __name__=='__main__':
    a=Arena()
    x=np.tile(a.m.qpos0,(36,1))
    x[:,0]=np.random.default_rng(3).uniform(0,1.4,len(x))
    x[:,2]+=.012*np.sum(x[:,0,None]>[.33,.55,.77],axis=1)
    for mode in range(4):
        a.draw(np.r_[1,1,12,0,0,0,x.flatten()],mode).save(f'arena{mode}.png')
    a.close()
