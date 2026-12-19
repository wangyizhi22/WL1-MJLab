"""Native CPU recheck, including backward perturbations while upright."""
from blind_eval import rollout
from leap import batch
from skills import *
from pathlib import Path
import sys
def push(a,n=100,levels=(4,6,8,10)):
    b=Batch(n,factory=scene,threads=5)
    rng=np.random.default_rng(945)
    b.reset(np.ones(n,bool),rng.uniform(-.095,.095,n))
    impulse=np.repeat(levels,n//4)
    peak=bad=late=v=0
    for t in range(390):
        if t==65:b.s[:,20]-=impulse
        b.advance(act(a,b))
        peak=np.maximum(peak,np.maximum(abs(angle(b.s)),abs(sensors(b.s)[4])))
        bad=np.maximum(bad,((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438)).any(1))
        if t>=330:
            late=np.maximum(late,abs(angle(b.s)))
            v+=abs(b.s[:,16])/60
    ok=(late<.10)&(peak<1.0)&(v<.05)&(bad==0)&(b.s[:,3]>.07)
    b.close()
    return ok.reshape(4,-1).sum(1)
def score(path):
    a=Actor().load(path)
    row=[str(path)]
    for mm in [8,10,11,12,-35,-50]:
        rng=np.random.default_rng(61235+mm)
        passed=0
        for depth in [.17,.26]:
            ok,_,_=rollout(a,mm,.423,-.32,rng.uniform(-.17,.18,50),rng.uniform(-.12,.12,50),depth)
            passed+=ok.sum()
        row.append(int(passed))
    _,c,r,ok=batch(a,np.tile(np.load('leap.npy'),(100,1)),np.random.default_rng(376).uniform(-.10,.10,100),True)
    return row+[int(ok.sum()),round(c.mean(),4),round(r.mean(),4)]+list(push(a))
if __name__=='__main__':
    with open(sys.argv[1],'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['policy','up8','up10','up11','up12','down35','down50','hop','clear_mm','rise_mm','push4_of25','push6_of25','push8_of25','push10_of25'])
        for path in sys.argv[2:]:
            row=score(path)
            print(row,flush=True)
            w.writerow(row)
            f.flush()
