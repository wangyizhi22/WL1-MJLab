"""Optimize a bounded symmetric joint target waveform; verify actual ballistic COM rise."""
from motion import *
from pathlib import Path
def batch(actor,plans,tilt,full=False):
    n=len(tilt)
    b=Batch(n,factory=scene,threads=5)
    b.reset(np.ones(n,bool),tilt)
    peak=bad=0
    C=[];Z=[];J=[]
    for t in range(270 if full else 101):
        h=-.34 if 18<=t<65 else (plans[:,t-65] if 65<=t<88 else 0.)
        b.advance(act(actor,b,h=h))
        C.append(b.clear.copy())
        Z.append(b.com.copy())
        J.append(b.s[:,[8,12]].copy())
        peak=np.maximum(peak,abs(angle(b.s)))
        bad=np.maximum(bad,((b.s[:,[8,12]]<-.37466)|(b.s[:,[8,12]]>.48437)).any(1))
    C=np.array(C);Z=np.array(Z)
    top=C[68:90].argmax(0)+68
    idx=np.arange(n)
    clear=C[top,idx]
    start=top.copy()
    for i in range(15):start-=(C[start,idx]>.0001)
    apex=Z[start,idx].copy()
    active=np.ones(n,bool)
    for j in range(1,11):
        active&=C[start+j,idx]>.0001
        apex=np.where(active,np.maximum(apex,Z[start+j,idx]),apex)
    rise=apex-Z[start,idx]
    events=np.sum((C[65:97]<=.0001)&(C[66:98]>.0001),axis=0)
    score=(clear*1000+rise*1000-3*np.maximum(0,events-1)-peak*3-bad*20-abs(b.s[:,16])-.3*abs(b.s[:,20]))
    valid=(events==1)&(peak<.24)&(bad==0)&(clear>.003)&(rise>.0005)&(abs(b.s[:,16])<.06)&(abs(angle(b.s))<.08)&(C[-1]<.0002)
    b.close()
    return score,clear*1000,rise*1000,valid
if __name__=='__main__':
    path='blind_20261219_113157/actor_192.pt'
    a=Actor().load(path)
    rng=np.random.default_rng(432)
    original=np.array([.45]*6+[-.35]*5+[0.]*12)
    best=original.copy()
    mean=best.copy()
    std=np.ones(23)*.75
    for epoch in range(18):
        q=(mean+rng.normal(size=(160,23))*std).clip(-.35,.46)
        q[0]=best
        score,clear,rise,ok=batch(a,q,np.zeros(len(q)))
        elite=q[score.argsort()[-16:]]
        best=elite[-1]
        mean=elite.mean(0)
        std=np.maximum(elite.std(0),.085)
        print(epoch,clear[score.argmax()],rise[score.argmax()],flush=True)
    np.save('leap.npy',best)
    with open('leap_test.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['file','wave','n','passed','clear_mm','com_rise_mm'])
        for model in ['stairs.pt',path,'blind_20261219_113157/actor_1024.pt']:
            for label,wave in [('standard',original),('optimized',best)]:
                score,c,r,ok=batch(Actor().load(model),np.tile(wave,(100,1)),np.random.default_rng(980).uniform(-.10,.10,100),True)
                w.writerow([model,label,len(c),ok.sum(),c.mean(),r.mean()])
                f.flush()
