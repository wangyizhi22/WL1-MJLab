"""CPU verification of all saved actors plus independent physical parameter sweeps."""
from brace_ppo import *
from reverse_kick import fallen,ucmd
@torch.no_grad()
def evaluate_actors():
    with open(out/'native.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('condition,actor,trials,resting,range_violations,min_valid_tilt_deg,max_valid_com_mm,below40'.split(','))
        for label,physics in [('nominal',{}),('extra30g',dict(extra=.03)),('less_grip',dict(mu=.65)),('slow_servo',dict(servo=.8)),('weak_wheel',dict(torque=.8))]:
            n=32
            b=Batch(n,factory=scene,**physics)
            fallen(b,-np.random.default_rng(10958).uniform(50,80,n))
            for _ in range(125):b.advance(ucmd(b,0,0))
            rest=b.s.copy()
            valid=(tilt(rest)>1.55)&(np.linalg.norm(rest[:,16:19],axis=1)<.01)&(np.linalg.norm(rest[:,19:22],axis=1)<.05)
            for path in sorted(out.glob('actor_*.pt')):
                b.s[:]=rest
                pi=net(4)
                pi.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                goal=np.zeros((n,2))
                best=tilt(rest);bad=np.zeros(n,bool);peak=np.zeros(n)
                for age in range(96):
                    u=pi(torch.from_numpy(features(b.s,goal,np.full(n,age)))).numpy()
                    bad|=drive(b,u,goal)
                    best=np.minimum(best,tilt(b.s))
                    peak=np.maximum(peak,b.com)
                vi=valid&~bad
                wr.writerow([label,path.stem,n,valid.sum(),bad.sum(),np.rad2deg(best[vi].min(initial=np.pi)),peak[vi].max(initial=0)*1000,((best<np.deg2rad(40))&vi).sum()])
                f.flush()
            b.close()
if __name__=='__main__':evaluate_actors()
