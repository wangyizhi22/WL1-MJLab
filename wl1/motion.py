from recover import *
def fall_control(actor,b,plan,t,front=True):
    if t<190:return np.zeros((b.n,4))
    if t<285:return reset_pose(b,.13)
    if t<360:return recovery(b,plan,t-285)
    return act(actor,b)
def recovery_test(sign,actor,n=100,**kw):
    b=Batch(n,factory=scene,**kw)
    rng=np.random.default_rng(1923)
    b.reset(np.ones(n,bool),np.deg2rad(sign*rng.uniform(45,85,n)))
    b.s[:,3]=.077
    b.s[:,16]=rng.uniform(-.05,.05,n)
    plan=np.tile(np.load('front.npy' if sign>0 else 'back.npy'),(n,1,1))
    limit=np.zeros(n,bool)
    peak=np.zeros(n)
    vel=0
    for t in range(610):
        b.advance(fall_control(actor,b,plan,t))
        if t==284:
            start=angle(b.s)
            stationary=(abs(b.s[:,20])<.10)&(abs(b.s[:,16])<.02)
        limit|=np.any((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438),1)
        if t>=510:
            peak=np.maximum(peak,np.maximum(abs(angle(b.s)),abs(sensors(b.s)[4])))
            vel+=abs(b.s[:,16])/100
    ok=(start*sign>1.0)&stationary&(peak<.13)&(vel<.06)&(~limit)&(b.s[:,3]>.075)
    b.close()
    return [sign,n,int(ok.sum()),round(np.degrees(start).mean(),2),int(limit.sum()),int(stationary.sum()),round(np.degrees(peak).mean(),2)]
def hop_cmd(t,lo,delay,extend,high,tuck):
    return np.where(t<60,0,np.where(t<90,lo,np.where(t<90+extend,high,np.where(t<90+extend+delay,tuck,0))))
def hop_test(actor,params,tilt):
    b=Batch(len(tilt),factory=scene)
    b.reset(np.ones(b.n,bool),tilt)
    clearance=[]
    com=[]
    bad=np.zeros(b.n,bool)
    for t in range(275):
        b.advance(act(actor,b,h=hop_cmd(t,*params)))
        clearance.append(b.clear.copy())
        com.append(b.com.copy())
        bad|=(abs(angle(b.s))>.25)|(b.s[:,8]<-.374663)|(b.s[:,8]>.48438)
    c=np.stack(clearance)
    z=np.stack(com)
    # Ignore initial leg retraction, only score the post-extension flight.
    q=c[94:118]
    end=q.argmax(0)+94
    take=end.copy()
    for _ in range(12):
        take-=c[take,np.arange(b.n)]>.0001
    rise=np.maximum.reduce([z[take+i,np.arange(b.n)] for i in range(6)])-z[take,np.arange(b.n)]
    ok=(q.max(0)>.003)&(rise>.0003)&(~bad)&(abs(b.s[:,16])<.06)&(abs(angle(b.s))<.08)&(c[-1]<.0001)
    b.close()
    return ok,q.max(0)*1000,rise*1000,(q>.0001).sum(0)*10
if __name__=='__main__':
    actor=Actor().load('stairs.pt')
    with open('recovery.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scenario','direction','trials','passed','start_deg','limit_violations','stationary','mean_end_peak_deg'])
        for label,config in [('nominal',{}),('friction_080',dict(mu=.80)),('mass_20g',dict(extra=.020)),('COM_1mm',dict(dx=.001))]:
            for sign in ([1,-1] if not config else [1]):
                row=[label]+recovery_test(sign,actor,100 if not config else 24,**config)
                print(row,flush=True)
                w.writerow(row)
    grid=np.stack(np.meshgrid([-.35,-.30,-.25,-.15], [5,8,11,14], np.arange(5,15),[.37,.45],[-.35,-.24]),-1).reshape(-1,5)
    ok,clear,rise,ms=hop_test(actor,grid.T,np.zeros(len(grid)))
    best=np.argmax(np.where(ok,clear+.25*rise,-100))
    print('selected',grid[best],ok[best],clear[best],rise[best],ms[best],flush=True)
    np.save('hop.npy',grid[best])
    with open('hop.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','trials','passed','clear_mm','COM_rise_mm','flight_ms'])
        for name,params in [('old',[-.35,15,10,.46,-.32]),('tuned',grid[best])]:
            ok,clear,rise,ms=hop_test(actor,params,np.random.default_rng(873).uniform(-.10,.10,100))
            row=[name,100,int(ok.sum()),clear.mean(),rise.mean(),ms.mean()]
            print(row)
            w.writerow(row)
