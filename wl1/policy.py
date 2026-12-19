import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
from sim import sensors
ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'config.json').read_text(encoding='utf8'))
ppo=cfg['ppo']
torch.set_num_threads(1)
def net(dims,out):
    a=[]
    for i,j in zip([12]+dims,dims):
        a.extend([nn.Linear(i,j),nn.ELU()])
    return nn.Sequential(*a,nn.Linear(dims[-1],out))

def obs(s,cmd):
    p,r,u,w,roll,leg=sensors(s)
    v,y,h=cmd.T
    return torch.from_numpy(np.stack([p*10,r/2,u*2,w/2,roll*10,leg*2,leg**2*5,v*2,y/2,h*2,s[:,19]/2,s[:,18]*3],1).astype('float32'))

class Actor(nn.Module):
    # Linear skip fitted to demonstrations, nonlinear correction learned by PPO.
    def __init__(self):
        super().__init__()
        self.skip=nn.Linear(12,4)
        self.res=net(cfg['network']['actorHiddenDims'],4)
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
    def forward(self,x):
        # Force zero correction at a steady reference and preserve left/right symmetry.
        p,r,u,w,roll,h,h2,v,y,target,wx,dz=x.unbind(1)
        err=torch.stack([p+.75*h+.26*h2,r,u-v,w-y,roll,h-target,h2-.5*target.square(),u-v,w-y,h-target,wx,dz],1)
        flip=x.new_tensor([1,1,1,-1,-1,1,1,1,-1,1,-1,1])
        signs=x.new_tensor([1,-1,1,-1])
        delta=(self.res(err)+signs*self.res(err*flip)-(1+signs)*self.res(torch.zeros_like(err)))*.5
        return self.skip(x)+.18*delta
    def imitate(self):
        from sim import controller
        s=np.zeros((8000,30))
        rng=np.random.default_rng(451)
        s[:,4]=1
        s[:,6]=rng.uniform(-.018,.018,len(s))
        s[:,4]=np.sqrt(1-s[:,6]**2)
        s[:,16:22]=rng.uniform(-1,1,(len(s),6))*[.35,0,.3,1,.46,1]
        s[:,8]=s[:,12]=rng.uniform(-.25,.25,len(s))
        cmd=rng.uniform(-1,1,(len(s),3))*[.36,1,.08]
        cmd[:,2]+=s[:,8]
        u=controller(s,*cmd.T)
        ok=(abs(u[:,[0,2]])<.03999).all(1)
        x=obs(s,cmd)[ok]
        a=torch.Tensor(u[ok])
        y=torch.stack([(a[:,0]+a[:,2])/.08,(a[:,2]-a[:,0])/.02,(a[:,1]+a[:,3])/13,(a[:,1]-a[:,3])/6],1)
        sol=torch.linalg.lstsq(torch.cat([x,torch.ones(len(x),1)],1),y,driver='gelsd').solution
        self.skip.weight.data.copy_(sol[:-1].T)
        self.skip.bias.data.copy_(sol[-1])
        print('BC samples',len(x),'rmse',((self(x)-y)**2).mean().sqrt().item())
    def load(self,path):
        self.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return self.eval()

def controls(action):
    drive,diff,leg,split=action.detach().cpu().numpy().T
    return np.stack([.04*drive-.01*diff,6.5*leg+3*split,.04*drive+.01*diff,6.5*leg-3*split],1).clip([-.04,-6.5]*2,[.04,6.5]*2)

def jump(t):
    # 100 Hz, relative angle commands in radians
    return np.select([t<50,t<90,t<100,t<115],[0.,-.35,.46,-.32],default=0.)
