"""Keep the 44 mm kick and balance networks fixed to isolate transfer loss."""
from tire_test import *
from reverse_ppo import Actor,Catch,policy,limit
import sys
first='--first' in sys.argv
levels=[35,38,40] if first else [35,38,40,42,44,46]
def run(diam,mu,soft):
    rng=np.random.default_rng(4722)
    n=50
    b=Batch(n*len(levels),factory=tire,diam=diam,grip=mu,soft=soft)
    degrees=np.repeat(levels,n)
    b.reset(np.ones(len(degrees),bool),-np.deg2rad(degrees+rng.uniform(-.5,.5,len(degrees))))
    b.s[:,3]+=(diam-44)/2000
    b.s[:,16]=rng.uniform(-.04,.04,len(degrees))
    b.s[:,20]=-rng.uniform(0.,1.,len(degrees))
    actor=Actor().load('stairs.pt')
    c=Catch(policy(Path('reverse/kick_064.pt')),len(degrees))
    late=err=rate=0
    bad=np.zeros(b.n,bool)
    for t in range(380):
        b.advance(c.step(actor,b))
        bad|=limit(b.s)
        if t>=280:
            late=np.maximum(late,tilt(b.s))
            err+=abs(b.s[:,16])/100
            rate=np.maximum(rate,abs(b.s[:,20]))
    ok=~bad&(late<.1)&(err<.05)&(rate<.6)&(b.s[:,3]>.070+(diam-44)/2000)
    b.close()
    return [[diam,mu,int(soft),k,n,ok[degrees==k].sum(),bad[degrees==k].sum()] for k in levels]
if __name__=='__main__':
    with open(folder/('catch_first.csv' if first else 'catch.csv'),'w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('diameter_mm,mu,compliant,initial_deg,n,passed,limit_exits'.split(','))
        for d in [44,50,55,60,65,70]:
            for mu,soft in [(.92,False),(1.4,True)]:
                rows=run(d,mu,soft)
                wr.writerows(rows);f.flush()
                print(rows,flush=True)
