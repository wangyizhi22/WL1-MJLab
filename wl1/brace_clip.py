"""Paired replay of every 40-degree handoff that passed in the deep-fold models."""
from brace_test import *
def clip(plan,src,dst):
    lo,hi=ranges[src]
    target=(lo+hi)/2+plan[:,:,2:]*((hi-lo)/2-.025)
    lo,hi=ranges[dst]
    replay=plan.copy()
    replay[:,:,2:]=np.clip((target-(lo+hi)/2)/((hi-lo)/2-.025),-1,1)
    return replay
if __name__=='__main__':
    with open(outdir/'paired.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('source,plan_id,source_min_deg,source_max_deg,replay,handoff_tick,min_tilt_deg,max_tilt_deg,min_leg_deg,max_leg_deg,range_ok,last_max_tilt_rad,last_mean_speed,last_max_omega,passed'.split(','))
        for src in ['deep','fold']:
            rows=np.loadtxt(outdir/(src+'_native.csv'),delimiter=',',skiprows=1)
            rows=rows[(rows[:,1]==40)&(rows[:,-1]==1)]
            plans=np.load(outdir/(src+'.npz'))['plans'].reshape(-1,24,4)[rows[:,0].astype(int)]
            for dst in ['stock','margin']:
                res=test(dst,clip(plans,src,dst),40)
                for r,s in zip(rows,res):wr.writerow([src,int(r[0]),r[5],r[6],dst,*s])
                print(src,dst,len(res),res[:,1].min(),res[:,5].sum(),res[:,-1].sum(),flush=True)
                f.flush()
