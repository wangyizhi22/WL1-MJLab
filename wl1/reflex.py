"""Velocity/leg tuning from proprioception. The controller receives no terrain data."""
from skills import *
from pathlib import Path
class Reflex:
    def __init__(self,params):
        self.cfg=params.T
        self.age=np.full(len(params),500)
    def ctrl(self,actor,b):
        v,base,tuck,extend,n1,n2,dv,th=self.cfg
        self.age+=1
        self.age[(self.age>=25)&(b.s[:,20]>th)]=0
        h=np.where(self.age<n1,tuck,np.where(self.age<n1+n2,extend,base))
        return act(actor,b,v+dv*(self.age<n1+n2),h)
def trial(actor,mm,params,depth,seed,steps=440):
    n=len(params)
    rng=np.random.default_rng(seed)
    b=Batch(n,mm/1000,factory=scene,depth=depth,threads=5)
    b.reset(np.ones(n,bool),rng.uniform(-.10,.10,n))
    b.s[:,1]=rng.uniform(-.15,.15,n)
    control=Reflex(params)
    peak=bad=late=err=0
    for t in range(steps):
        b.advance(control.ctrl(actor,b))
        p,_,v,_,r,_=sensors(b.s)
        peak=np.maximum(peak,np.maximum(abs(angle(b.s)),abs(r)))
        bad=np.maximum(bad,np.any((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438),axis=1))
        if t>=steps-60:
            late=np.maximum(late,abs(p))
            err+=abs(v-params[:,0])/60
    ok=(b.s[:,1]>.33+2*depth+.12)&(peak<.55)&(late<.14)&(err<.07)&(abs(b.s[:,2])<.16)&(bad==0)&(abs(b.s[:,3]-(.0835+mm*.003))<.022)
    score=ok*6+np.minimum(b.s[:,1],1)-peak-err-bad
    b.close()
    return ok,score
def search(a):
    rng=np.random.default_rng(177)
    lo=np.array([.34,-.315,-.345,-.34,2,2,-.35,.95])
    hi=np.array([.61,.35,.45,.45,12,14,.15,3.4])
    candidates=rng.uniform(lo,hi,(360,8))
    for i in range(4):
        ok,score=trial(a,12,candidates,.205+.01*i,i+20,steps=391)
        elite=candidates[score.argsort()[-24:]]
        print(i,ok.sum(),elite[-1],flush=True)
        np.save('reflex_candidates.npy',elite)
        candidates=np.vstack([elite,(elite[rng.integers(0,24,336)]+rng.normal(size=(336,8))*(hi-lo)*.11).clip(lo,hi)])
    grid=np.repeat(elite,8,axis=0)
    s=0
    for i,mm in enumerate([10,11,12,12,13]):
        ok,score=trial(a,mm,grid,.18+i*.015,410+i)
        s+=score.reshape(-1,8).sum(1)
    winner=elite[s.argmax()]
    print(winner,flush=True)
    np.save('reflex.npy',winner)
if __name__=='__main__':
    a=Actor().load('blind_20261219_113157/actor_192.pt')
    search(a)
    with open('reflex.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['riser_mm','n','passes'])
        for mm in [0,8,9,10,11,12,13,14,-20,-35,-50]:
            total=0
            for i,d in enumerate([.17,.26]):
                ok,score=trial(a,mm,np.tile(np.load('reflex.npy'),(50,1)),d,970+i,steps=465)
                total+=ok.sum()
            print(mm,total,flush=True)
            w.writerow([mm,100,total]);f.flush()
