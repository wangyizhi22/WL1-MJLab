"""Rear kick: no skid. Run from WL1 with the native interpreter."""
from skills import *
from model import LOW,HIGH
import mujoco as mj
from pathlib import Path
out=Path('reverse')
out.mkdir(exist_ok=True)
def tilt(s):
    return np.arccos((1-2*(s[:,5]**2+s[:,6]**2)).clip(-1,1))
def ucmd(b,w,h):
    u=np.zeros((b.n,4))
    u[:,::2]=.04*np.clip(w,-1,1)
    u[:,1::2]=np.clip(42*(np.clip(h,-.345,.45)-b.s[:,[8,12]]),-6.5,6.5)
    return u
def limit(s):
    j=s[:,[8,12]]
    return ((j<LOW)|(j>HIGH)).any(1)
def settled(scale=1.,h=0.,n=1,**kw):
    b=Batch(n,threads=0 if n==1 else 6,factory=scene,torque=scale,**kw)
    fallen(b,np.full(n,-68.))
    for i in range(125):b.advance(ucmd(b,0,h))
    return b
def contacts(b,idx=0):
    m=b.m;d=mj.MjData(m)
    d.qpos[:]=b.s[idx,1:16];d.qvel[:]=b.s[idx,16:]
    mj.mj_forward(m,d)
    case=tires=0
    for i,c in enumerate(d.contact):
        f=np.zeros(6)
        mj.mj_contactForce(m,d,i,f)
        if m.geom(c.geom[1]).name=='case':case+=f[0]
        if m.geom(c.geom[1]).name in ('tireL','tireR'):tires+=f[0]
    cx=d.subtree_com[1,0]
    return np.array([case,tires,d.subtree_com[1,2]*1000,(d.body('hubL').xpos[0]-cx)*1000])
def pulses():
    actor=Actor().load('stairs.pt')
    with open(out/'direct.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('scale,stall_model_Nm,mode,start_deg,closest_deg,final_deg,peak_abs_wheel_rpm,dx_mm,case_N0,wheels_N0,com_z_mm0,wheel_lead_mm0,peak_com_gain_mm,passed'.split(','))
        for scale in (1.,1.5,2.,3.,4.):
            b=settled(scale)
            start=b.s.copy()
            a0=contacts(b)
            for mode in ['reverse','brake','swing','forward']:
                b.s[:]=start
                tr=[];handoff=False;late=err=0;bad=False
                for t in range(360):
                    if mode=='reverse':w=-1. if t<100 else 0.
                    if mode=='forward':w=1. if t<100 else 0.
                    if mode=='brake':w=-1. if t<30 else 0.
                    if mode=='swing':w=1. if t<22 else (-1. if t<62 else (1. if t<69 else 0.))
                    handoff|=tilt(b.s)[0]<.46
                    u=act(actor,b) if handoff else ucmd(b,w,0.)
                    b.advance(u)
                    bad|=limit(b.s)[0]
                    if t>=260:
                        late=max(late,tilt(b.s)[0])
                        err+=abs(b.s[0,16])/100
                    tr.append([t,*b.s[0],*contacts(b),w,tilt(b.s)[0]])
                tr=np.asarray(tr)
                if scale==1:np.save(out/f'{mode}.npy',tr)
                passed=bool(handoff and not bad and late<.10 and err<.05 and b.s[0,3]>.070)
                row=[scale,round(.04*scale,3),mode,*np.degrees([tilt(start)[0],min(tr[:,-1]),tr[-1,-1]]),max(abs(tr[:,25]))*30/np.pi,1000*(b.s[0,1]-start[0,1]),*a0,max(tr[:,-4])-a0[2],int(passed)]
                wr.writerow([round(x,5) if isinstance(x,float) else x for x in row]);f.flush()
            b.close()
            print('pulse',scale,flush=True)
# CEM: asymmetric torque pulses, brake, reversal, both servo target trajectories
def search(scale,epochs=16,n=192):
    actor=Actor().load('stairs.pt')
    rng=np.random.default_rng(621242)
    seeds=[settled(scale,h) for h in [-.335,0,.43]]
    starts=np.stack([b.s[0] for b in seeds])
    for b in seeds:b.close()
    b=Batch(n,threads=7,factory=scene,torque=scale)
    mean=np.zeros((16,4));std=np.ones_like(mean)*1.8
    mean[:4,0]=-1.4
    mean[4:7,0]=.5
    mean[7:10,0]=-1.2
    elite=None;best=-100
    with open(out/f'cem_{scale}.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['epoch','n','closest_deg','max_com_gain_mm','handoffs','stable','score'])
        for ep in range(epochs):
            plans=mean+std*rng.normal(size=(n,16,4))
            ids=rng.integers(3,size=n)
            plans[:n//3,:,2:]=0
            plans[n//3:2*n//3,:,0]=rng.choice([-1.5,0,1.5],size=(n//3,16),p=[.55,.15,.30])
            if elite is not None:
                plans[:16]=elite
                ids[:16]=eid
                ids[16:n//2]=rng.choice(eid,n//2-16)
            b.s[:]=starts[ids]
            x0=b.s[:,1].copy()
            peak=tilt(b.s)
            score=np.full(n,-100.)
            bad=np.zeros(n,bool);handoff=bad.copy()
            z0=None;zmax=0
            for t in range(128):
                w,h,d,s=plans[:,t//8].T
                u=ucmd(b,np.stack([w-d,w+d],1),.05+.39*np.stack([h-s,h+s],1))
                if handoff.any():u[handoff]=act(actor,b)[handoff]
                b.advance(u)
                p=tilt(b.s);bad|=limit(b.s)
                if z0 is None:z0=b.com.copy()
                zmax=np.maximum(zmax,np.where(bad,0,b.com-z0))
                peak=np.minimum(peak,np.where(bad,np.pi,p))
                handoff|=(p<.40)&~bad
                score=np.maximum(score,-p+2*(b.com-z0)-.0005*abs(b.s[:,20])-bad*4)
            if handoff.any():
                for i in range(240):
                    b.advance(act(actor,b));bad|=limit(b.s)
                    if i>=140:handoff&=(tilt(b.s)<.10)&(abs(b.s[:,16])<.06)
            ok=handoff&~bad&(b.s[:,3]>.07)
            score+=ok*4-.10*bad
            idx=score.argsort()[-16:]
            elite=plans[idx].copy();eid=ids[idx].copy()
            mean=.2*mean+.8*elite.mean(0);std=np.maximum(elite.std(0),.42)
            if score.max()>best:
                best=score.max()
                np.savez(out/f'candidate_{scale}.npz',plan=elite[-1],initial=starts[eid[-1]],success=ok[idx[-1]])
            wr.writerow([ep+1,n,np.degrees(peak.min()),zmax.max()*1000,int((peak<.40).sum()),int(ok.sum()),score.max()]);f.flush()
            if ep%4==3:print(scale,ep+1,round(np.degrees(peak.min()),3),ok.sum(),flush=True)
    b.close()
if __name__=='__main__':
    pulses()
    for factor in [1,2,4]:search(factor)
