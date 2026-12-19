"""Hold-out tests at 100Hz for the handoff from the kick network to the balance policy."""
from reverse_ppo import *
import sys
def evalone(name,angles,rates,vel,delay=0,mode='tilted',steps=380,**physics):
    n=len(angles)
    b=Batch(n,factory=scene,threads=6,**physics)
    actor=Actor().load('stairs.pt')
    if name!='baseline':c=Catch(policy(out/(name+'.pt')),n)
    if mode=='flat':
        fallen(b,-np.abs(angles))
        for _ in range(110):b.advance(ucmd(b,0,0.))
        still=(tilt(b.s)>1.55)&(abs(b.s[:,20])<.05)&(abs(b.s[:,16])<.01)
    else:
        b.reset(np.ones(n,bool),-np.deg2rad(angles))
        b.s[:,16]=vel
        b.s[:,20]=-rates
        still=np.ones(n,bool)
    t0=b.s[:,1].copy()
    bad=np.zeros(n,bool)
    backward=late=err=rate=0;near=tilt(b.s)
    for i in range(steps):
        if i<delay:u=ucmd(b,0.,0.)
        elif name=='baseline':u=act(actor,b)
        else:u=c.step(actor,b)
        b.advance(u)
        bad|=limit(b.s)
        backward=np.maximum(backward,t0-b.s[:,1])
        near=np.minimum(near,tilt(b.s))
        if i>=steps-100:
            late=np.maximum(late,tilt(b.s))
            err+=abs(b.s[:,16])/100
            rate=np.maximum(rate,abs(b.s[:,20]))
    ok=still&~bad&(late<.10)&(err<.05)&(rate<.60)&(b.s[:,3]>.07)
    b.close()
    return ok,bad,backward,np.rad2deg(near),still
def scan():
    rng=np.random.default_rng(276078)
    a=np.repeat(np.arange(34,50,2),12)
    n=len(a);v=rng.uniform(-.06,.06,n)
    rate=rng.uniform(-.2,1.2,n)
    with open(out/'selection.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['model','passes','n','limit','mean_distance','by_angle_34_to_48'])
        for p in ['baseline']+[f'kick_{x:03}' for x in range(16,321,16)]:
            if p!='baseline' and not (out/(p+'.pt')).is_file():continue
            ok,bad,dx,_,_=evalone(p,a,rate,v,steps=295)
            row=[p,int(ok.sum()),n,int(bad.sum()),round(dx[ok].mean(),4) if ok.any() else 0,' '.join(map(str,ok.reshape(-1,12).sum(1)))]
            wr.writerow(row);f.flush();print(row,flush=True)
def validate(best):
    n=100
    with open(out/'test.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['mode','degrees_or_rate','delay_ms','model','passes','n','limit','max_rear_m_for_passes','closest_deg','valid_start'])
        for mode,groups,d in [('flat',[95],0),('tilted',[35,38,40,42,44,46],0),('tilted',[38,40,42],2),('push',[14,16,18,20],0)]:
            rng=np.random.default_rng(4722+d)
            for level in groups:
                a=level+rng.uniform(-.5,.5,n)
                v=rng.uniform(-.04,.04,n)
                r=rng.uniform(0.,1.,n)
                if mode=='flat':a=rng.uniform(50,80,n)
                if mode=='push':a=rng.uniform(-1,1,n);r=level+rng.uniform(-.3,.3,n)
                for p in ['baseline',best]:
                    ok,bad,dx,near,still=evalone(p,a,r,v,d,mode)
                    row=[mode,level,10*d,p,int(ok.sum()),n,int(bad.sum()),round(dx[ok].max(),4) if ok.any() else '',round(near.min(),3),int(still.sum())]
                    wr.writerow(row);f.flush();print(row,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:scan()
    else:validate(sys.argv[1])
