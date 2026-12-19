from approach import *
with open('approach_test.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['riser_mm','bias_mm','trials','passed','mean_peak_deg','late_speed_mae'])
    for h in [10,12,13,14,15,16,18,20]:
        actor=Actor().load('stairs.pt')
        params=np.tile(np.load(f'approach{min(h,12)}.npy'),(100,1))
        for bias in ([0,-5,5,-10,10] if h==12 else [0]):
            ok,score,peak,err=test(h,params,seed=8303,actor=actor,bias=bias*.001,steps=435)
            row=[h,bias,len(ok),int(ok.sum()),round(np.degrees(peak.mean()),3),round(err.mean(),5)]
            print(row,flush=True)
            w.writerow(row)
            f.flush()
