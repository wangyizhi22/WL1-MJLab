from blind_eval import *
with open('blind_compare.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['policy','speed','leg','riser_mm','trials','passes','peak_deg','error'])
    for p in ['stairs.pt']+[f'blind_20261219_113157/actor_{k:03d}.pt' for k in [192,512,768,1024]]:
        for row in evaluate(p,.423,-.32,n=100):
            w.writerow(row);f.flush()
