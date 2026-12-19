from rear_guard import *
import torch
from pathlib import Path
from policy import obs,controls
def support(step=0,visual=False):
    return guard(step,.060,.038,visual)
@torch.no_grad()
def hold(actor,b):
    x=obs(b.s,np.zeros((b.n,3)))
    x[:,0]-=.136
    return controls(actor(x))
def rest(b):
    u=np.zeros((b.n,4))
    u[:,1::2]=40*(-b.s[:,[8,12]])+.60
    return u
def check(a,dynamic,n=100):
    b=Batch(n,factory=support)
    rng=np.random.default_rng(886)
    if not dynamic:
        b.reset(np.ones(n,bool),rng.uniform(-.25,-.04,n))
        b.s[:,16]=rng.uniform(-.04,.04,n)
    limit=0
    peak=0
    late=0
    speed=0
    for t in range(650):
        if dynamic and t==65:b.s[:,20]-=rng.uniform(12,20,n)
        u=hold(a,b) if dynamic or t>=195 else rest(b)
        b.advance(u)
        if t==194:
            still=(abs(angle(b.s))>.45)&(abs(b.s[:,20])<.05)&(abs(b.s[:,16])<.01)
        limit=np.maximum(limit,((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438)).any(1))
        peak=np.maximum(peak,-angle(b.s))
        if t>=550:
            late=np.maximum(late,abs(angle(b.s)))
            speed+=abs(b.s[:,16])/100
    ok=(late<.09)&(speed<.02)&(limit==0)&(b.s[:,3]>.07)
    if not dynamic:ok&=still
    print('dynamic',dynamic,'pass',ok.sum(),'peak angle',np.degrees(peak).mean(),'late speed',speed.mean(),'rearward travel',-b.s[:,1].mean(),'limit',limit.sum())
    b.close()
if __name__=='__main__':
    a=Actor().load('blind_20261219_113157/actor_192.pt')
    Path('rear_support_experiment.xml').write_text(support(visual=True))
    check(a,False)
    check(a,True)
