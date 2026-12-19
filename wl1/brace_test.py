"""Verify search candidates in native MuJoCo with a balance handoff."""
from brace import *
from reverse_kick import ucmd
from reverse_ppo import Actor,act,angle
def candidates(profile):
    data=np.load(outdir/(profile+'.npz'))
    stat=data['stats']
    print(profile,stat.shape,'within limits, below 40',((stat[...,3]==0)&(stat[...,0]<40)).sum())
    plans=data['plans'].reshape(-1,24,4)
    st=stat.reshape(-1,5)
    ids=np.unique(np.r_[np.argsort(st[:,0]+100*(st[:,3]>0))[:384],np.arange(0,len(plans),67)])
    return plans[ids],ids
def test(profile,plans,threshold=40,steps=530,save=None,**physics):
    b=Batch(len(plans),factory=world,threads=7,profile=profile,**physics)
    base=settled(**physics)
    b.s[:]=base.s[0];base.close()
    a=Actor().load('stairs.pt')
    near=tilt(b.s)
    far=near.copy()
    handed=np.full(b.n,-1)
    mn=mx=b.s[:,8].copy()
    late=v=rate=0
    lo,hi=ranges[profile]
    hist=[]
    for t in range(steps):
        if t<192:
            u=action(b,plans,t,profile)
            new=(handed<0)&(tilt(b.s)<np.deg2rad(threshold))
            handed[new]=t
            mask=handed>=0
            if mask.any():u[mask]=act(a,b)[mask]
        else:
            u=ucmd(b,0.,0.)
            mask=handed>=0
            if mask.any():u[mask]=act(a,b)[mask]
        b.advance(u)
        if save is not None:hist.append(b.s.copy())
        near=np.minimum(near,tilt(b.s))
        far=np.maximum(far,tilt(b.s))
        q=b.s[:,[8,12]]
        mn=np.minimum(mn,q.min(1));mx=np.maximum(mx,q.max(1))
        if t>=steps-100:
            late=np.maximum(late,tilt(b.s))
            v=v+np.linalg.norm(b.s[:,16:18],axis=1)/100
            rate=np.maximum(rate,np.linalg.norm(b.s[:,19:22],axis=1))
    valid=(mn>=lo)&(mx<=hi)
    ok=valid&(handed>=0)&(late<.10)&(v<.05)&(rate<.6)&(b.s[:,3]>.07)
    if save is not None:np.savez_compressed(save,states=hist,plans=plans)
    res=np.stack([handed,np.rad2deg(near),np.rad2deg(far),np.rad2deg(T+mn),np.rad2deg(T+mx),valid,late,v,rate,ok],1)
    b.close()
    return res
if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or ranges:
        plans,ids=candidates(name)
        with open(outdir/(name+'_native.csv'),'w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow('plan_id,threshold_deg,handoff_tick,min_tilt_deg,max_tilt_deg,min_leg_deg,max_leg_deg,range_ok,last_max_tilt_rad,last_mean_speed,last_max_omega,passed'.split(','))
            for th in ([40,25,12] if name in ('fold','deep') else [40]):
                res=test(name,plans,th)
                for i,r in zip(ids,res):wr.writerow([i,th,*r])
                f.flush()
                print(name,th,len(res),res[:,1].min(),(res[:,0]>=0).sum(),res[:,-1].sum(),flush=True)
