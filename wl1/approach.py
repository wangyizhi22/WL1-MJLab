from motion import *
from model import fk,T
def command(b,params,bias=0):
    v,pre,raise_dist,tuck_dist,brake_dist,boost,amplitude=params.T
    # Estimated axle X in the simulation (known stair coordinates).
    x=b.s[:,1]+bias+.00356-.0615*np.sin(angle(b.s))
    d=np.where(x<.389,.33-x,np.where(x<.609,.55-x,np.where(x<.829,.77-x,2)))
    h=np.select([d>.145,d>raise_dist,d>tuck_dist,d>-.011],[0.,pre,.44,amplitude],default=0.)
    speed=v+np.where((d<.122)&(d>brake_dist),boost,0)
    return speed,h
def test(mm,params,seed=0,random=True,actor=None,steps=405,bias=0,**physics):
    actor=actor or Actor().load('stairs.pt')
    n=len(params)
    rng=np.random.default_rng(seed)
    b=Batch(n,factory=scene,step=mm*.001,**physics)
    if random:
        b.reset(np.ones(n,bool),rng.uniform(-.10,.10,n))
        b.s[:,1]=rng.uniform(-.03,.03,n)
    peak=late=err=bad=0
    for t in range(steps):
        v,h=command(b,params,bias)
        b.advance(act(actor,b,v,h))
        p,_,s,_,roll,_=sensors(b.s)
        peak=np.maximum(peak,np.maximum(abs(angle(b.s)),abs(roll)))
        bad=np.maximum(bad,((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438)).any(1))
        if t>=steps-60:
            late=np.maximum(late,abs(p))
            err+=abs(s-params[:,0])/60
    finish=(peak<.55)&(late<.14)&(err<.06)&(abs(b.s[:,2])<.15)&(b.s[:,1]>.89)&(abs(b.s[:,3]-(.0835+3*mm*.001))<.01)&(bad==0)
    score=finish*5+np.minimum(1.,b.s[:,1])-peak-err-bad
    b.close()
    return finish,score,peak,err
if __name__=='__main__':
    rng=np.random.default_rng(42)
    n=650
    candidates=rng.uniform([.355,-.34,.04,.015,.0,-.26,-.34],[.54,.25,.095,.032,.052,.31,.25],(n,7))
    for level in [12,10]:
        ok,score,_,_=test(level,candidates,seed=97,steps=355)
        print('trial',level,ok.sum(),candidates[score.argmax()],flush=True)
        np.save(f'candidates{level}.npy',candidates[score.argsort()[-20:]])
        if ok.sum()>0:
            f=candidates[score.argsort()[-min(ok.sum(),20):]]
            ok,score,_,_=test(level,np.repeat(f,12,0),seed=102)
            best=score.reshape(-1,12).mean(1).argmax()
            print('selected',level,f[best],ok.reshape(-1,12)[best].sum(),flush=True)
            np.save(f'approach{level}.npy',f[best])
