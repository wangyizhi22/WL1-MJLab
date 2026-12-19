"""Refit symmetric/asymmetric pulses on each tire, instead of only replaying stock actions."""
from tire_test import *
def optimize(diameter,mu,soft):
    n=144
    b=Batch(n,factory=tire,diam=diameter,grip=mu,soft=soft)
    rest,_,_=start(diameter,mu,soft)
    rng=np.random.default_rng(15239)
    plans=make_plans()
    elite=plans[:16]
    batch=[];metrics=[]
    for j in range(12):
        p=rng.standard_normal((n,24,4))*1.2
        p[:16]=elite
        p[16:96]=elite[rng.integers(16,size=80)]+p[16:96]*(.5-.027*j)
        p[96:120]=elite.mean(0)+p[96:120]*np.maximum(elite.std(0),.2)
        p[120:132,:,3]=p[120:132,:,2]
        p=p.clip(-1,1).astype('float32')
        stats=evaluate(b,p,rest,'stock')
        score=-stats[:,0]+.10*stats[:,1]-100*(stats[:,3]>0)
        elite=p[np.argsort(score)[-16:]]
        batch.append(p);metrics.append(stats)
    b.close()
    np.savez_compressed(folder/f'search_{diameter}_{mu}_{int(soft)}.npz',plans=batch,stats=metrics,rest=rest)
    stats=np.concatenate(metrics)
    ok=stats[stats[:,3]==0]
    return [diameter,mu,int(soft),len(stats),len(ok),ok[:,0].min(),(ok[:,0]<40).sum()]
if __name__=='__main__':
    with open(folder/'search.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('diameter_mm,mu,compliant,trials,valid,min_tilt_deg,below40'.split(','))
        for diam,mu,soft in [(44,.92,False),(44,1.4,True),(50,1.4,True),(60,1.4,True),(70,1.4,True)]:
            row=optimize(diam,mu,soft)
            wr.writerow(row);f.flush();print(row,flush=True)
