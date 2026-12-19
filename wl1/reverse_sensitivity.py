from reverse_test import *
with open(out/'sensitivity.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['model','deg','delay_ms','passed','n','limit','peak_rear_m_success'])
    for key,kw,delay in [('delay10',{},1),('delay20',{},2),('mu0.65',dict(mu=.65),0),('weaker_wheel',dict(torque=.8),0),('weaker_servo',dict(servo=.8),0),('extra_30g',dict(extra=.030),0),('com_fwd2mm',dict(dx=.002),0)]:
        for ang in [30,35,38,40]:
            rng=np.random.default_rng(22106+ang)
            a=ang+rng.uniform(-.5,.5,50)
            v=rng.uniform(-.04,.04,50)
            r=rng.uniform(0.,1.,50)
            ok,bad,dx,near,still=evalone('kick_064',a,r,v,delay,**kw)
            wr.writerow([key,ang,delay*10,ok.sum(),len(ok),bad.sum(),round(dx[ok].max(),4) if ok.any() else ''])
            f.flush()
