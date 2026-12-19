import numpy as np
import mujoco as mj
from mujoco import rollout
from model import xml, LOW, HIGH, T, ik

class Batch:
    def __init__(self,n,step=0,threads=7,**physics):
        self.n=n
        factory=physics.pop('factory',xml)
        self.m=mj.MjModel.from_xml_string(factory(step,**physics))
        self.pool=rollout.Rollout(nthread=threads)
        self.data=[mj.MjData(self.m) for _ in range(max(threads,1))]
        self.s=np.zeros((n,30))
        self.reset(np.ones(n,bool),np.zeros(n))
    def reset(self,mask,tilt):
        self.s[mask]=0
        self.s[mask,1:16]=self.m.qpos0
        self.s[mask,4]=np.cos(tilt/2)
        self.s[mask,6]=np.sin(tilt/2)
        self.s[mask,3]=.02205+.0615*np.cos(tilt)+.003567*np.sin(tilt)
    def advance(self,u):
        state,sens=self.pool.rollout(self.m,self.data,self.s,u[:,None,:],nstep=5)
        self.clear=sens[:,-1,[2,5]].min(1)-.022; self.com=sens[:,-1,8]; self.s=state[:,-1].copy()
    def close(self):
        self.pool.close()

def sensors(s):
    w,x,y,z=s[:,4:8].T
    pitch=np.arcsin((2*(w*y-x*z)).clip(-1,1))
    roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    speed=(1-2*(y*y+z*z))*s[:,16]+2*(x*y+w*z)*s[:,17]+2*(x*z-w*y)*s[:,18]
    return pitch,s[:,20],speed,s[:,21],roll,(s[:,8]+s[:,12])*.5

def controller(s,v,yaw,h,params=(.30,.015,.060,.004)):
    p,r,u,w,roll,leg=sensors(s)
    kp,kd,kv,kw=params
    drive=kp*(p+.15*leg+.13*leg**2+.0011)+kd*r+kv*(u-v)+.00063662*u/.022
    diff=kw*(yaw-w)+.00208*yaw
    out=np.empty((len(s),4))
    out[:,0]=drive-diff
    out[:,2]=drive+diff
    out[:,1]=40*(h-s[:,8])+.60
    out[:,3]=40*(h-s[:,12])+.60
    return out.clip([-.04,-6.5]*2,[.04,6.5]*2)
