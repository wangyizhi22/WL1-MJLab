from skills import *
def reset_pose(b,tgt=.12):
    u=np.zeros((b.n,4))
    u[:,1::2]=40*(tgt-b.s[:,[8,12]])
    return u
def recover_trial(theta=65,n=120):
    actor=Actor().load('policy.pt')
    b=Batch(n,factory=scene)
    f=np.load('front.npy')
    plan=np.tile(f,(n,1,1))
    fallen(b,np.full(n,theta))
    target=np.repeat(np.linspace(.08,.195,12),10)
    handoff=np.tile(np.arange(55,75,2),12)
    for i in range(95):b.advance(reset_pose(b,target[:,None]))
    peak=np.zeros(n)
    for t in range(290):
        u=act(actor,b)
        u[t<handoff]=recovery(b,plan,t)[t<handoff]
        b.advance(u)
        if t>200:peak=np.maximum(peak,abs(angle(b.s)))
    ok=(peak<.15)&(abs(b.s[:,16])<.08)
    print(ok.reshape(-1,10).astype(int),peak.min())
    b.close()
if __name__=='__main__':recover_trial()
