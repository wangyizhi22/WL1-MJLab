"""Hybrid early takeover in simulation. Original balance action continues until trigger.
No restart if the casing is down, the kick times out, or there is a joint overrun."""
from reverse_test import *
class SafeCatch(Catch):
    def __init__(self,pi,n):
        super().__init__(pi,n)
        self.blocked=np.zeros(n,bool)
    def guard(self,b):
        self.blocked|=(tilt(b.s)>np.deg2rad(53))|limit(b.s)|(~self.ready&(self.age>=60))
    def step(self,actor,b):
        self.guard(b)
        u=super().step(actor,b)
        u[self.blocked]=0.
        return u
def check(angle0,wait,mode='static',n=100):
    rng=np.random.default_rng(9092+angle0)
    b=Batch(n,threads=6,factory=scene)
    if mode=='flat':
        fallen(b,-rng.uniform(48,80,n))
        for i in range(110):b.advance(ucmd(b,0,0))
    else:
        b.reset(np.ones(n,bool),-np.deg2rad(angle0+rng.uniform(-.5,.5,n)))
        b.s[:,16]=rng.uniform(-.04,.04,n)
        b.s[:,20]=rng.uniform(-1,0,n)
    a=Actor().load('stairs.pt')
    c=SafeCatch(policy(out/'kick_064.pt'),n)
    x0=b.s[:,1].copy()
    late=speed=peak=rate=0
    bad=np.zeros(n,bool)
    for t in range(380):
        if t<wait:
            c.guard(b)
            u=act(a,b);u[c.blocked]=0
        else:u=c.step(a,b)
        b.advance(u)
        peak=np.maximum(peak,x0-b.s[:,1])
        bad|=limit(b.s)
        if t>=280:
            late=np.maximum(late,tilt(b.s));speed+=abs(b.s[:,16])/100;rate=np.maximum(rate,abs(b.s[:,20]))
    ok=~bad&~c.blocked&(late<.10)&(speed<.05)&(rate<.60)&(b.s[:,3]>.07)
    b.close()
    return [angle0,wait*10,n,int(ok.sum()),int(c.blocked.sum()),int(bad.sum()),round(peak[ok].max(),4) if ok.any() else '']
if __name__=='__main__':
    with open(out/'takeover.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['start_deg','balance_before_kick_ms','trials','passed','blocked','limit','max_rear_m_success'])
        for p in [95,35,38,40,42]:
            for d in ([0] if p==95 else [0,1,2,4,6]):
                row=check(p,d,'flat' if p==95 else 'static')
                print(row,flush=True);wr.writerow(row);f.flush()
