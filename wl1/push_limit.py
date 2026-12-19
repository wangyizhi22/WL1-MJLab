from focus_test import *
with open('push_limit.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','rad_s','passed','trials'])
    for path in ['stairs.pt','blind_20261219_113157/actor_192.pt','blind_20261219_120932/actor_192.pt','blind_20261219_120932/actor_320.pt']:
        for levels in [[10,11,12,13],[14,15,16,17]]:
            r=push(Actor().load(path),100,levels)
            print(path,levels,r,flush=True)
            for i,k in enumerate(levels):w.writerow([path,k,r[i],25])
            f.flush()
