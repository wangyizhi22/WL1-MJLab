from blind_eval import *
from pathlib import Path
with open('depth_test.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','riser_mm','depth_mm','passes','n'])
    for name in ['blind_20261219_120932/actor_128.pt','blind_20261219_113157/actor_192.pt']:
        a=Actor().load(name)
        rng=np.random.default_rng(2689)
        for mm in [10,11,-35]:
            for dep in [.15,.21,.30]:
                ok,_,_=rollout(a,mm,.423,-.32,rng.uniform(-.20,.20,50),rng.uniform(-.12,.12,50),dep,steps=490)
                w.writerow([name,mm,round(dep*1000),ok.sum(),len(ok)])
                f.flush()
