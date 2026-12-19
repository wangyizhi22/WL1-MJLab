from automatic import *
actor=Actor().load('stairs.pt')
rng=np.random.default_rng(9273)
with open('autotest.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['pitch_kick_rad_s','auto_pass','reached_end','guard','max_tilt_rad','late_peak_rad','joint_limit'])
 for sign in [1,-1]:
    rates=sign*rng.uniform(16,21,100)
    result=check(actor,rates)
    for row in zip(rates,*result):w.writerow(row)
    print(sign,int(result[0].sum()),int(result[2].sum()))
