"""Flat-only 50 Hz PPO. Separate wheels and servo targets, 20-degree command slew."""
from brace import *
from reverse_ppo import torch,nn
from time import time
out=outdir/'ppo'
out.mkdir(exist_ok=True)
lo,hi=LOW,np.deg2rad(60)-T
def net(n):
    return nn.Sequential(nn.Linear(19,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,n))
def features(s,goal,age):
    w,x,y,z=s[:,4:8].T
    return np.column_stack([2*(w*y-x*z),2*(w*x+y*z),1-2*(x*x+y*y),s[:,3]*40,s[:,16:19],s[:,19:22]/8,s[:,[8,12]]*2.5,s[:,[22,26]]/6.5,s[:,[24,28]]/62,goal*2,age/96]).astype('float32').clip(-4,4)
def drive(b,a,goal):
    cmd=np.clip(a,-1,1)
    target=(lo+hi)/2+cmd[:,2:]*((hi-lo)/2-.025)
    goal+=np.clip(target-goal,-np.deg2rad(20),np.deg2rad(20))
    u=np.zeros_like(a)
    u[:,::2]=cmd[:,:2]*.04
    invalid=np.zeros(len(a),bool)
    for _ in range(2):
        u[:,1::2]=np.clip(42*(goal-b.s[:,[8,12]]),-6.5,6.5)
        b.advance(u)
        q=b.s[:,[8,12]]
        invalid|=((q<lo)|(q>hi)).any(1)
    return invalid
def train(total=192,n=1024):
    from gpu import GpuBatch
    torch.manual_seed(12488)
    pi=net(4).cuda();vf=net(1).cuda()
    opt=torch.optim.Adam(pi.parameters(),lr=.0008)
    cv=torch.optim.Adam(vf.parameters(),lr=.002)
    init=settled();rest=init.s[0].copy();init.close()
    b=GpuBatch(n,0,factory=scene)
    age=np.zeros(n,int)
    goal=np.zeros((n,2))
    b.s[:]=rest
    def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    start=time()
    with open(out/'progress.csv','w',newline='') as f,open(out/'view.bin','wb') as movie:
        wr=csv.writer(f)
        wr.writerow('epoch,policy_steps,mean_reward,min_valid_tilt_deg,peak_valid_com_mm,ended,range_exits,below40,kl,sec'.split(','))
        for it in range(1,total+1):
            std=tensor([.65]*4)*(1-.64*it/total)
            buf=[];ends=badcount=hits=0
            best=np.pi;peak=0
            with torch.no_grad():
                for t in range(48):
                    x=tensor(features(b.s,goal,age))
                    mu=pi(x);a=mu+torch.randn_like(mu)*std
                    before=tilt(b.s)
                    bad=drive(b,a.cpu().numpy(),goal)
                    p=tilt(b.s);age+=1
                    hit=(p<np.deg2rad(40))&~bad
                    done=bad|hit|(age>=96)
                    best=min(best,p[~bad].min(initial=np.pi))
                    peak=max(peak,b.com[~bad].max(initial=0))
                    reward=22*(before-p)+.12*np.clip((b.com-.01777)*1000,-3,12)+.8*(1.657-p)+hit*12-bad*4
                    ends+=done.sum();badcount+=bad.sum();hits+=hit.sum()
                    if t%3==0:
                        head=[it,(it-1)*48+t+1,0,ends-hits,hits,reward.mean()]
                        movie.write(np.r_[head,b.s[:36,1:16].ravel()].astype('<f4').tobytes())
                    buf.append((x,mu,a,vf(x).squeeze(1),tensor(reward),tensor(~done)))
                    age[done]=0;goal[done]=0;b.s[done]=rest
                movie.flush()
                X,M,A,V,R,D=map(torch.stack,zip(*buf))
                adv=torch.zeros_like(R);g=0;nextv=vf(tensor(features(b.s,goal,age))).squeeze(1)
                for j in reversed(range(48)):
                    g=R[j]+.99*D[j]*nextv-V[j]+.99*.95*D[j]*g
                    adv[j]=g;nextv=V[j]
                target=(V+adv).flatten()
                adv=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
                X,M,A=[z.flatten(0,1) for z in [X,M,A]]
            for _ in range(4):
                for ix in torch.randperm(n*48,device='cuda').chunk(4):
                    pred=pi(X[ix])
                    ratio=(.5*(((A[ix]-M[ix])/std)**2-((A[ix]-pred)/std)**2).sum(1)).clamp(-15,15).exp()
                    loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()+.001*pred.square().mean()
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(pi.parameters(),.8);opt.step()
                    cv.zero_grad();(vf(X[ix]).squeeze(1)-target[ix]).square().mean().backward();nn.utils.clip_grad_norm_(vf.parameters(),1.);cv.step()
                with torch.no_grad():kl=.5*((pi(X)-M)/std).square().sum(1).mean().item()
                if kl>.018:break
            row=[it,it*n*48,R.mean().item(),np.degrees(best),peak*1000,ends,badcount,hits,kl,round(time()-start,2)]
            wr.writerow(row);f.flush()
            if it%16==0:
                print(*row,flush=True)
                torch.save(pi.state_dict(),out/f'actor_{it:03}.pt')
    b.close()
if __name__=='__main__':train()
