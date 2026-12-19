from policy import Actor,obs,controls,torch
from sim import Batch, sensors, np
from v12 import scene
import csv
def angle(s):
    w,x,y,z=s[:,4:8].T
    return np.arctan2(2*(w*y-x*z),1-2*(x*x+y*y))
@torch.no_grad()
def act(actor,b,v=0,h=0):
    cmd=np.zeros((b.n,3))
    cmd[:,0]=v
    cmd[:,2]=h
    return controls(actor(obs(b.s,cmd)))
def fallen(b,angles,steps=190):
    b.reset(np.ones(b.n,bool),np.deg2rad(angles))
    b.s[:,3]=.077
    for i in range(steps):b.advance(np.zeros((b.n,4)))
def recovery(b,plan,t):
    wheel,leg=plan[:,min(t//5,plan.shape[1]-1)].T
    u=np.stack([wheel*.04,leg*6.5,wheel*.04,leg*6.5],1)
    pos=b.s[:,[8,12]]
    u[:,1::2]=np.clip(u[:,1::2],44*(-.35-pos),44*(.46-pos))
    return u
def search(sign,epochs=16,n=180):
    rng=np.random.default_rng(51+sign)
    b=Batch(n,factory=scene)
    fallen(b,np.full(n,sign*65.))
    from recover import reset_pose
    for i in range(95):b.advance(reset_pose(b,.13))
    start=b.s.copy()
    length=15
    mean=np.zeros((length,2))
    std=np.ones_like(mean)*1.35
    best=-1e5
    for epoch in range(epochs):
        b.s[:]=start
        plan=(mean+rng.normal(size=(n,length,2))*std).clip(-1,1)
        if epoch:plan[0]=winner
        scores=np.full(n,-1e5)
        bad=np.zeros(n,bool)
        for t in range(5*length):
            b.advance(recovery(b,plan,t))
            p=angle(b.s)
            quality=-abs(p)-.045*abs(b.s[:,20])-.15*abs(b.s[:,16])+1.8*b.s[:,3]-.1*abs(b.s[:,8])
            bad|=(b.s[:,8]<-.375)|(b.s[:,8]>.485)
            scores=np.maximum(scores,quality-2*bad)
        elite=plan[scores.argsort()[-18:]]
        mean=.15*mean+.85*elite.mean(0)
        std=np.maximum(elite.std(0),.21)
        if scores.max()>best:
            best=scores.max()
            winner=plan[scores.argmax()].copy()
            np.save('front.npy' if sign>0 else 'back.npy',winner)
        print(sign,epoch,round(best,4),flush=True)
    b.close()
if __name__=='__main__':
    search(1,30,320)
    search(-1,16,160)
