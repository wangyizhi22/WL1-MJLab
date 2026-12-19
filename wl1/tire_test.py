"""Paired tire sensitivity test. Diameter in mm. Fixed hub and motor parameters."""
from brace import *
from reverse_kick import contacts,ucmd
from skills import angle
import mujoco as mj
folder=Path('tires')
folder.mkdir(exist_ok=True)
def tire(step=0,diam=44,grip=.92,soft=False,**kw):
    root=ET.fromstring(scene(step,**kw))
    radius=diam/2000
    for side in 'LR':
        hub=root.find(f".//body[@name='hub{side}']")
        g=hub.find(f"geom[@name='tire{side}']")
        g.set('mass',str(.0163*diam/44))
        g.set('size',str(radius))
        g.set('priority','1')
        g.set('friction',f'{grip} .001 .0001')
        if soft:
            g.set('solref','.018 1')
            g.set('solimp','.8 .9 .003')
        hub.find("geom[@material='rubber']").set('size',f'{radius} .007')
    return ET.tostring(root,encoding='unicode')
def start(diam,grip,soft):
    b=Batch(1,threads=0,factory=tire,diam=diam,grip=grip,soft=soft)
    b.reset(np.ones(1,bool),np.deg2rad([-68.]))
    b.s[:,3]=.077+(diam-44)/2000
    for i in range(190):b.advance(np.zeros((1,4)))
    for i in range(125):b.advance(ucmd(b,0,0))
    values=contacts(b)
    d=mj.MjData(b.m);d.qpos[:]=b.s[0,1:16];mj.mj_forward(b.m,d)
    pen=diam/2-1000*d.body('hubL').xpos[2]
    rest=b.s[0].copy()
    b.close()
    return rest,values,pen
def make_plans():
    # Same commands across tire conditions, including the strongest stock candidates.
    archive=np.load(outdir/'stock.npz')
    st=archive['stats'].reshape(-1,5)
    p=archive['plans'].reshape(-1,24,4)
    ids=np.r_[st[:,0].argsort()[:32],np.arange(96)*331]
    a=p[ids].copy()
    mid=-(LOW+HIGH)/(HIGH-LOW-.05)
    a[0,:,:2]=-1
    a[0,:,2:]=mid
    a[1,:,:2]=1
    a[1,:,2:]=mid
    a[2:5,:,:2]=-1
    for i in range(3):
        a[i+2,:,2:]=np.where((np.arange(24)//(i+1))[:,None]%2,1,-1)
    return a
def run():
    plans=make_plans()
    np.save(folder/'commands.npy',plans)
    results=[];rests=[]
    with open(folder/'sweep.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('diameter_mm,mu,compliant,wheel_g,stall_force_N_per_wheel,rest_pitch_deg,rest_rate,case_N,tires_N,com_z_mm,wheel_ahead_mm,penetration_mm,reverse_min_tilt_deg,plans,valid,min_tilt_deg,max_com_gain_mm,below40'.split(','))
        for diam in [44,50,55,60,65,70,80,90]:
            for grip,soft in [(.92,False),(.92,True),(1.4,False),(1.4,True)]:
                rest,loads,pen=start(diam,grip,soft)
                b=Batch(len(plans),factory=tire,diam=diam,grip=grip,soft=soft)
                stats=evaluate(b,plans,rest,'stock')
                b.close()
                rests.append(rest);results.append(stats)
                ok=stats[:,3]==0
                good=stats[ok]
                row=[diam,grip,int(soft),16.3*diam/44,80/diam,np.degrees(angle(rest[None])[0]),np.linalg.norm(rest[19:22]),*loads,pen,stats[0,0],len(plans),ok.sum(),good[:,0].min(initial=180),good[:,1].max(initial=0)-loads[2],(good[:,0]<40).sum()]
                wr.writerow(row);f.flush()
                print(diam,grip,int(soft),np.round([row[5],pen,row[15],row[16]],2),flush=True)
    np.savez_compressed(folder/'sweep.npz',rests=rests,stats=results)
if __name__=='__main__':run()
