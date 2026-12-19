"""Specialist for wheel reversal + kick. Use the original stance controller after handoff."""
from reverse_kick import *
import torch,torch.nn as nn
def net(output=2):
    return nn.Sequential(nn.Linear(9,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,output))
def xobs(s,age):
    p=angle(s)
    return np.stack([np.sin(p),np.cos(p),s[:,20]/8,s[:,16],s[:,18],(s[:,8]+s[:,12]),(s[:,22]+s[:,26])/12,(s[:,24]+s[:,28])/120,np.minimum(age/35,1)],1).clip(-3,3).astype('float32')
def kick(s,a):
    h=s[:,[8,12]]
    u=np.zeros((len(s),4))
    # Negative command drives wheels towards the rear. Absolute limits kept.
    u[:,::2]=.04*np.clip(a[:,0:1]-.94,-1,1)
    u[:,1::2]=np.clip(np.clip(6.5*a[:,1:2],-6.5,6.5),50*(-.34-h),50*(.43-h))
    return u
def policy(path):
    pi=net()
    pi.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return pi.eval()
class Catch:
    def __init__(self,pi,n):
        self.pi=pi
        self.age=np.zeros(n,int)
        self.ready=np.zeros(n,bool)
        self.active=np.zeros(n,bool)
    @torch.no_grad()
    def step(self,actor,b):
        u=act(actor,b)
        p=angle(b.s)
        self.active|=(p<-.29)|((p<-.04)&(b.s[:,20]<-5))
        self.ready|=self.active&((p>-.245)&(b.s[:,20]>0)|(self.age>=90))
        fire=self.active&~self.ready
        if fire.any():
            a=self.pi(torch.from_numpy(xobs(b.s,self.age))).numpy()
            u[fire]=kick(b.s,a)[fire]
        self.age+=fire
        return u
def train(total=320,n=1024):
    from gpu import GpuBatch
    from time import time
    torch.manual_seed(7302)
    rng=np.random.default_rng(2182)
    device='cuda'
    pi=net().to(device); vf=net(1).to(device)
    nn.init.zeros_(pi[-1].weight)
    pi[-1].bias.data.copy_(torch.tensor([-.10,-.60],device=device))
    opt=torch.optim.Adam(pi.parameters(),lr=.00065)
    cv=torch.optim.Adam(vf.parameters(),lr=.002)
    init=settled();rest=init.s[0].copy();init.close()
    b=GpuBatch(n,0,factory=scene)
    age=np.zeros(n,int)
    flat=np.zeros(n,bool)
    def reset(mask):
        k=mask.sum()
        p=np.deg2rad(rng.uniform(-48,-29,k))
        b.reset(mask,p)
        b.s[mask,16]=rng.uniform(-.11,.11,k)
        b.s[mask,20]=rng.uniform(-2.5,1.,k)
        flat[mask]=rng.uniform(size=k)<.20
        b.s[mask&flat]=rest
        age[mask]=0
    reset(np.ones(n,bool))
    start=time()
    def T(a):return torch.as_tensor(a,device=device,dtype=torch.float32)
    with open(out/'ppo.csv','w',newline='') as f,open(out/'view.bin','wb') as movie:
        wr=csv.writer(f);wr.writerow(['epoch','steps','mean_reward','seated_episodes','seated_handoffs','tilted_episodes','tilted_handoffs','kl','sec'])
        for it in range(1,total+1):
            std=T([.27,.35])*(1-.65*it/total)
            buf=[]
            count=np.zeros(4,int)
            with torch.no_grad():
                for t in range(48):
                    x=T(xobs(b.s,age))
                    mu=pi(x)
                    a=mu+torch.randn_like(mu)*std
                    before=angle(b.s)
                    b.advance(kick(b.s,a.cpu().numpy()))
                    p=angle(b.s);r=b.s[:,20]
                    age+=1
                    bad=limit(b.s)|(abs(p)>1.93)|(abs(b.s[:,16])>1.85)
                    capture=(p>-.245)&(r>0)&~bad
                    done=bad|capture|(age>=90)|(~flat&(p<-1.30))
                    reward=9*(p-before)-.024-.017*np.minimum(abs(r),12)+.05*np.clip(b.s[:,3]/.08,0,1)
                    reward+=capture*(8+2*np.exp(-((r-4)/4)**2)-np.abs(b.s[:,16]))
                    reward-=bad*4+(done&~capture&~flat)*3.
                    reward+=flat*(1.5*(p-before)+np.clip((b.com-.01777)*30,-.12,.8))
                    count+=[(done&flat).sum(),(capture&flat).sum(),(done&~flat).sum(),(capture&~flat).sum()]
                    if t%3==0:
                        head=[it,(it-1)*48+t+1,0,count[0]+count[2]-count[1]-count[3],count[1]+count[3],reward.mean()]
                        movie.write(np.r_[head,b.s[:36,1:16].ravel()].astype('<f4').tobytes())
                    buf.append((x,mu,a,vf(x).squeeze(1),T(reward),T(~done)))
                    if done.any():reset(done)
                movie.flush()
                X,M,A,V,R,D=map(torch.stack,zip(*buf))
                adv=torch.zeros_like(R);g=0;nextv=vf(T(xobs(b.s,age))).squeeze(1)
                for j in reversed(range(48)):
                    g=R[j]+.99*D[j]*nextv-V[j]+.99*.95*D[j]*g
                    adv[j]=g
                    nextv=V[j]
                target=(V+adv).flatten()
                adv=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
                X,M,A=[z.flatten(0,1) for z in [X,M,A]]
            for _ in range(4):
                for ix in torch.randperm(n*48,device=device).chunk(4):
                    pred=pi(X[ix])
                    ratio=(.5*(((A[ix]-M[ix])/std)**2-((A[ix]-pred)/std)**2).sum(1)).clamp(-15,15).exp()
                    loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()+.001*(pred.square()).mean()
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(pi.parameters(),.8);opt.step()
                    cv.zero_grad();(vf(X[ix]).squeeze(1)-target[ix]).square().mean().backward();nn.utils.clip_grad_norm_(vf.parameters(),1.);cv.step()
                with torch.no_grad():kl=.5*((pi(X)-M)/std).square().sum(1).mean().item()
                if kl>.018:break
            row=[it,it*n*48,round(R.mean().item(),6),*count.tolist(),round(kl,5),round(time()-start,2)]
            wr.writerow(row);f.flush()
            if it%16==0 or it==total:
                print(*row,flush=True)
                torch.save(pi.state_dict(),out/f'kick_{it:03}.pt')
    b.close()
if __name__=='__main__':train()
