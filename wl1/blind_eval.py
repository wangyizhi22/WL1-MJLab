"""Unseen stair tests. Geometry and position are never sent to the network."""
from skills import *
from motion import hop_test
import sys
def rollout(a,mm,speed,leg,x0,tilt,depth,steps=465):
    n=len(tilt)
    b=Batch(n,mm/1000.,factory=scene,depth=depth)
    b.reset(np.ones(n,bool),tilt)
    b.s[:,1]=x0
    peak=late=err=bad=0
    for t in range(steps):
        b.advance(act(a,b,speed,leg))
        p,_,v,_,roll,h=sensors(b.s)
        peak=np.maximum(peak,np.maximum(abs(angle(b.s)),abs(roll)))
        bad=np.maximum(bad,((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438)).any(1))
        if t>=steps-60:
            err=err+abs(v-speed)/60
            late=np.maximum(late,abs(p))
    finish=(b.s[:,1]>.33+depth*2+.12)&(abs(b.s[:,2])<.15)&(peak<.55)&(err<.06)&(late<.14)&(bad==0)&(abs(b.s[:,3]-(.0835+.003*mm))<.022)
    b.close()
    return finish,peak,err
def tune(path):
    a=Actor().load(path)
    rng=np.random.default_rng(789)
    g=np.stack(np.meshgrid(np.linspace(.36,.58,8),np.linspace(-.32,.24,9)),-1).reshape(-1,2)
    speeds,legs=np.repeat(g,4,axis=0).T
    score=np.zeros(len(g))
    for height in [10,11,12,14]:
        ok,peak,err=rollout(a,height,speeds,legs,rng.uniform(-.15,.15,len(legs)),rng.uniform(-.11,.11,len(legs)),.22)
        score+=(ok-.04*peak-.02*err).reshape(len(g),4).sum(1)
        print(height,ok.sum(),g[score.argmax()],score.max(),flush=True)
    return g[score.argmax()]
def evaluate(path,v,h,n=100):
    rng=np.random.default_rng(85971)
    a=Actor().load(path)
    for mm in [8,9,10,11,12,14,16,-20,-35,-50]:
        totals=[]
        for depth in (.17,.26):
            x0=rng.uniform(-.17,.18,n//2)
            tilt=rng.uniform(-.12,.12,n//2)
            totals.append(rollout(a,mm,v,h,x0,tilt,depth))
        ok,p,e=[np.concatenate(t) for t in zip(*totals)]
        yield [path,v,h,mm,n,int(ok.sum()),float(np.degrees(p.mean())),float(e.mean())]
if __name__=='__main__':
    paths=sys.argv[2:]
    with open(sys.argv[1],'w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['policy','speed','leg','riser_mm','trials','passes','peak_deg','error'])
        for path in paths:
            v,h=tune(path)
            for row in evaluate(path,v,h):
                wr.writerow(row)
                print(row,flush=True)
                f.flush()
