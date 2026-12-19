from reflex import *
rng=np.random.default_rng(32)
a=Actor().load('blind_20261219_113157/actor_192.pt')
elite=np.load('reflex_candidates.npy')
elite[0]=np.load('reflex.npy')
for i in range(4):
    p=np.repeat(elite,5,axis=0)+rng.normal(size=(120,8))*[.032,.045,.09,.04,1.4,2,.04,.36]
    p=np.vstack([elite,p.clip([.335,-.33,-.34,-.345,1,2,-.34,1.2],[.52,.08,.42,.25,10,14,.2,4.9])])
    score=0
    for j,mm in enumerate([9,11,12,10,8]):
        ok,s=trial(a,mm,p,.19+.02*(j%3),986+i*10+j,steps=447)
        score+=s
    elite=p[score.argsort()[-24:]]
    print(i,score.max(),elite[-1],flush=True)
    np.save('robust.npy',elite[-1])
with open('robust.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['riser_mm','n','passes'])
    for mm in [0,6,8,9,10,11,12,13,14,-20,-35,-50]:
        n=0
        for i,d in enumerate([.17,.26]):
            ok,s=trial(a,mm,np.tile(elite[-1],(50,1)),d,515+i,steps=475)
            n+=ok.sum()
        w.writerow([mm,100,n])
        f.flush()
