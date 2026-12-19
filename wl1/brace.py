"""Closed-chain rear self-righting search. No geometry changes or external impulses."""
from reverse_kick import settled, tilt, Batch, scene, LOW, HIGH, np, Path, csv
from model import T, fk
import xml.etree.ElementTree as ET
outdir=Path('brace')
outdir.mkdir(exist_ok=True)
ranges={'stock':(LOW,HIGH),'extend':np.deg2rad([10,77])-T,'fold':np.deg2rad([-26,77])-T}
ranges.update({k:np.deg2rad([a,60])-T for k,a in [('mid',-14),('deep',-21)]})
ranges['margin']=np.deg2rad([2,65])-T
def world(step=0,profile='stock',**kw):
    root=ET.fromstring(scene(step,**kw))
    for side in 'LR':
        root.find(f".//joint[@name='servo{side}']").set('range',' '.join(map(str,ranges[profile])))
    return ET.tostring(root,encoding='unicode')
def action(b,plan,t,profile):
    # 80 ms knots. Alternate or sync the two legs, use independent wheel drives.
    v=plan[:,t//8,:]
    lo,hi=ranges[profile]
    target=(lo+hi)/2+v[:,2:]*((hi-lo)/2-.025)
    u=np.empty((len(plan),4))
    u[:,::2]=.04*v[:,:2]
    u[:,1::2]=np.clip(42*(target-b.s[:,[8,12]]),-6.5,6.5)
    return u
def evaluate(b,plan,start,profile):
    b.s[:]=start
    lo,hi=ranges[profile]
    best=tilt(b.s)
    high=np.zeros(len(best))
    peak=np.zeros(len(best))
    worst=np.zeros(len(best))
    offaxis=np.zeros(len(best))
    for t in range(plan.shape[1]*8):
        b.advance(action(b,plan,t,profile))
        q=b.s[:,[8,12]]
        worst=np.maximum(worst,np.maximum(lo-q,q-hi).max(1))
        best=np.minimum(best,tilt(b.s))
        high=np.maximum(high,b.com)
        peak=np.maximum(peak,b.s[:,20])
        w,x,y,z=b.s[:,4:8].T
        offaxis=np.maximum(offaxis,abs(2*(x*w+y*z)))
    return np.stack([np.rad2deg(best),high*1000,peak,np.rad2deg(worst),offaxis],1)
def run(profile,iters=28,k=384):
    from gpu import GpuBatch
    rng=np.random.default_rng(23054)
    base=settled()
    start=base.s[0].copy()
    base.close()
    b=GpuBatch(3*k,0,factory=world,profile=profile)
    count=24
    elites=None
    plans=[];stats=[]
    with open(outdir/(profile+'.csv'),'w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('epoch,group,n,within_range,min_tilt_deg,max_com_mm,max_pitch_rate,below_40_deg'.split(','))
        for epoch in range(iters):
            a=rng.normal(size=(3,k,count,4))*1.6
            # Broad search plus periodic extensions with swept frequency and phase.
            j=k//3
            phase=np.arange(count)[None,:]*rng.uniform(.65,2.7,(j,1))+rng.uniform(0,6.28,(j,1))
            for g in range(3):
                a[g,:j,:,2]=2*np.sin(phase)
                a[g,:j,:,3]=2*np.sin(phase+rng.uniform(-3.14,3.14,(j,1)))
                a[g,:j,:,0]=2*np.sin(phase+rng.uniform(-3.14,3.14,(j,1)))
                a[g,:j,:,1]=a[g,:j,:,0]
                if elites is not None:
                    e=elites[g]
                    a[g,j:]=e.mean(0)+a[g,j:] * np.maximum(e.std(0)*.63,.18)
                    a[g,j:j+len(e)]=e
                if g==0:a[g,:,:,3]=a[g,:,:,2];a[g,:,:,1]=a[g,:,:,0]
                if g==1:a[g,:,:,3]=-a[g,:,:,2]
            a=a.clip(-1,1).astype('float32')
            results=evaluate(b,a.reshape(-1,count,4),start,profile).reshape(3,k,5)
            plans.append(a);stats.append(results)
            elites=[]
            for g,name in enumerate(['sync','opposite','free']):
                deg,z,v,over,side=results[g].T
                ok=over==0
                reward=-deg+.17*z+.06*v-100*(~ok)-2*over
                idx=reward.argsort()[-max(4,k//16):]
                elites.append(a[g,idx])
                wr.writerow([epoch+1,name,k,ok.sum(),deg[ok].min(initial=180),z[ok].max(initial=0),v[ok].max(initial=0),((deg<40)&ok).sum()])
            f.flush()
            if epoch%4==3:print(profile,epoch+1,np.min(results[:,:,0],axis=1),flush=True)
    np.savez_compressed(outdir/(profile+'.npz'),plans=plans,stats=stats,start=start)
    b.close()
if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ranges:run(name)
