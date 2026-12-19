"""Symmetric and asymmetric four-channel cross entropy method. No external assist."""
from motion import *
def drive(b,a):
    pos=b.s[:,[8,12]]
    u=a*np.array([.04,6.5,.04,6.5])
    u[:,1::2]=np.clip(u[:,1::2],40*(-.337-pos),40*(.445-pos))
    return u
def run():
    rng=np.random.default_rng(6217)
    n=240
    b=Batch(n,threads=5,factory=scene)
    fallen(b,np.full(n,-68.))
    fixed=b.s.copy()
    actor=Actor().load('stairs.pt')
    best=-1e6
    with open('back_trials.csv','w',newline='') as log:
        wr=csv.writer(log)
        wr.writerow(['initial_leg','epoch','n','closest_tilt_deg','success','top_score'])
        for target in [-.32,.40,.06]:
            b.s[:]=fixed
            for i in range(90):b.advance(reset_pose(b,target))
            start=b.s.copy()
            mean=np.zeros((24,4))
            std=np.ones_like(mean)*1.65
            for epoch in range(16):
                b.s[:]=start
                a=np.clip(mean+std*rng.normal(size=(n,*mean.shape)),-1,1)
                a[:n//3,:,2:]=a[:n//3,:,:2]
                if epoch:a[0]=prev
                score=np.full(n,-1e5)
                bad=np.zeros(n,bool)
                minang=np.full(n,4.)
                balancing=np.zeros(n,bool)
                for t in range(144):
                    u=drive(b,a[:,t//6])
                    if balancing.any():u[balancing]=act(actor,b)[balancing]
                    b.advance(u)
                    w,x,y,z=b.s[:,4:8].T
                    p=np.arccos((1-2*(x*x+y*y)).clip(-1,1))
                    bad|=np.any((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438),1)
                    minang=np.minimum(minang,p+4.*bad)
                    balancing|=(p<.30)&(~bad)
                    score=np.maximum(score,-p+1.4*b.s[:,3]-.003*np.abs(b.s[:,20])-4*bad)
                success=balancing&(p<.15)&~bad
                score+=success*4
                prev=a[score.argmax()]
                elite=a[score.argsort()[-20:]]
                mean=elite.mean(0)
                std=np.maximum(elite.std(0),.27)
                if score.max()>best:
                    best=score.max()
                    np.savez('back_experimental.npz',target=target,commands=prev)
                wr.writerow([target,epoch,n,np.degrees(minang.min()),success.sum(),score.max()])
                log.flush()
    b.close()
if __name__=='__main__':run()
