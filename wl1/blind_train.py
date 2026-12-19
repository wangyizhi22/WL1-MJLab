"""Native MuJoCo + PyTorch, BC warm start and clipped PPO for WL1."""
from policy import *
from sim import Batch
from v12 import scene
from motion import hop_cmd
import argparse,time,csv

def run(args):
    if args.focus and not (args.init and args.stairs):
        raise ValueError('Use --focus with --stairs and --init PATH')
    if args.mjlab:
        from gpu import GpuBatch as Engine
    else:
        Engine=Batch
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    actor=Actor()
    dest=Path(args.out)
    dest.mkdir(parents=True,exist_ok=False)
    if args.init:
        actor.load(args.init)
    else:
        actor.imitate()
    torch.save(actor.state_dict(),dest/'initial.pt')
    critic=net(cfg['network']['criticHiddenDims'],1)
    device='cuda:0' if args.mjlab else 'cpu'
    actor.to(device)
    critic.to(device)
    print('PPO',device,torch.cuda.get_device_name(0) if args.mjlab else 'native MuJoCo',flush=True)
    actor.skip.requires_grad_(False)
    opt=torch.optim.Adam(actor.res.parameters(),lr=.000019 if args.focus else .000065)
    cv=torch.optim.Adam(critic.parameters(),lr=ppo['learningRate'])
    n=args.envs
    length=ppo['numStepsPerEnv']
    if args.live and n<36:raise ValueError('live needs 36 environments')
    frames=(dest/'view.bin').open('wb') if args.live else None
    start=time.time()
    log=(dest/'progress.csv').open('w',newline='')
    writer=csv.writer(log)
    writer.writerow(['update','steps','terrain_mm','mean_reward','falls','crossings','kl','seconds'])
    (dest/'run.json').write_text(json.dumps(vars(args),indent=2))
    std=torch.tensor([.042,.05,.065,.04],device=device)
    spread=lambda k:rng.uniform(-1,1,k)
    if args.focus: teacher=Actor().load(args.init).to(device)
    b=None
    for it in range(1,args.updates+1):
        # Each block maintains continuous trajectories across PPO batch boundaries.
        if (it-1)%16==0:
            if b:b.close()
            step=[0.,.005,0.,.008,0.,.010][((it-1)//16)%6]
            if args.stairs:
                step=[.009,0.,-.024,.010,0.,.008,-.035,.011][((it-1)//16)%8]
            if args.focus:
                step=[.010,.011,0.,-.035,.012,.011,0.,-.024][((it-1)//16)%8]
            b=Engine(n,step,**({'factory':scene} if args.stairs else {}))
            t=np.zeros(n,int)
            cmd=np.zeros((n,3))
            hop=np.zeros(n,bool)
            def reset(mask):
                k=mask.sum()
                t[mask]=0
                b.reset(mask,spread(k)*.10)
                hop[mask]=False
                if step:
                    cmd[mask]=np.stack([.44+.085*spread(k),np.zeros(k),.105*spread(k)-.06],1)
                    b.s[mask,1]=.135*spread(k)
                    if args.focus:
                        cmd[mask,0]=.423+.046*spread(k)
                        cmd[mask,2]=-.296+.04*spread(k)
                else:
                    cmd[mask]=rng.uniform(-1,1,(k,3))*[.42,1.3,.29]
                    hop[mask]=True
                    b.s[mask,1]=rng.uniform(0,1.25,k)
                    t[mask]=rng.integers(0,45,k)
                    cmd[hop&mask]=0
                    if args.focus:
                        hop[mask]=spread(k)>0
            reset(np.ones(n,bool))
        buf=[]
        falls=cross=0
        with torch.no_grad():
            for _ in range(length):
                cmd[hop,2]=hop_cmd(t[hop],-.35,5,6,.45,-.35)
                if args.focus and not step:
                    push=(~hop)&(t==53)
                    b.s[push,20]-=rng.uniform(2.0,8.0,push.sum())
                x=obs(b.s,cmd).to(device)
                mean=actor(x)
                a=mean+torch.randn_like(mean)*std
                val=critic(x).flatten()
                oldx=b.s[:,1].copy()
                b.advance(controls(a))
                p,r,v,w,roll,h=sensors(b.s)
                fail=(abs(p)>.55)|(abs(roll)>.5)|(b.s[:,3]<.043+min(0,3*step) if args.stairs else b.s[:,3]<.043)
                reward=(.85*np.exp(-((cmd[:,0]-v)/.14)**2)+.35*np.exp(-((cmd[:,1]-w)/.45)**2)
                    +.4*np.exp(-(p/.12)**2-(roll/.12)**2)+.25*np.exp(-((cmd[:,2]-h)/.09)**2)
                    -.03*np.minimum(r*r,9)-5.*fail)
                if step:
                    end=.92 if args.stairs else .58
                    across=(oldx<end)&(b.s[:,1]>=end)
                    reward+=2*across+np.clip(70*(b.s[:,1]-oldx),-.5,.5)
                    cross+=across.sum()
                else:
                    reward+=hop*(t>=96)*(t<106)*np.clip(b.clear/.004,0,3)*2.5
                    if args.focus:
                        reward+=hop*(t>=90)*(t<100)*np.clip(b.s[:,18]*4,0,2)
                        reward+=(~hop)*(t>65)*np.exp(-np.square(p/.06)-np.square(v/.18))
                    reward-=hop*(t>120)*np.minimum(2,abs(v)+abs(r)*.15)
                if frames and len(buf)%3==0:
                    # Raw qpos snapshots from actual training worlds 0..35, before reset.
                    header=[it,(it-1)*length+len(buf)+1,step*1000,falls+fail.sum(),cross,reward.mean()]
                    frames.write(np.concatenate([header,b.s[:36,1:16].ravel()]).astype('<f4').tobytes())
                    frames.flush()
                t+=1
                done=fail|(t>=(375 if step else 170))
                falls+=fail.sum()
                buf.append((x,mean,a,val,torch.Tensor(reward).to(device),torch.Tensor(~done).to(device)))
                if done.any():reset(done)
            X,M,A,V,R,D=map(torch.stack,zip(*buf))
            nextv=critic(obs(b.s,cmd).to(device)).flatten()
            adv=torch.zeros_like(R)
            gae=0
            for j in reversed(range(length)):
                delta=R[j]+ppo['gamma']*D[j]*nextv-V[j]
                gae=delta+ppo['gamma']*ppo['lam']*D[j]*gae
                adv[j]=gae
                nextv=V[j]
            returns=(V+adv).flatten()
            advantages=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
            X,M,A=[v.flatten(0,1) for v in (X,M,A)]
        for epoch in range(ppo['numLearningEpochs']):
            for i in torch.randperm(n*length,device=device).chunk(ppo['numMiniBatches']):
                pred=actor(X[i])
                ratio=torch.exp(.5*(((A[i]-M[i])/std).square()-((A[i]-pred)/std).square()).sum(1))
                eps=ppo['clipParam']
                loss=-torch.min(ratio*advantages[i],ratio.clamp(1-eps,1+eps)*advantages[i]).mean()
                if args.focus:
                    with torch.no_grad():ref=teacher(X[i])
                    loss+=.012*((pred-ref)/std).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(),ppo['maxGradNorm'])
                opt.step()
                vf=(critic(X[i]).flatten()-returns[i]).square().mean()
                cv.zero_grad()
                vf.backward()
                nn.utils.clip_grad_norm_(critic.parameters(),1.)
                cv.step()
            with torch.no_grad():
                kl=.5*((actor(X)-M)/std).square().sum(1).mean().item()
            if kl>ppo['desiredKl']*1.5:break
        row=[it,it*n*length,round(step*1000),round(R.mean().item(),5),falls,cross,round(kl,6),round(time.time()-start,2)]
        writer.writerow(row)
        log.flush()
        if it%4==0 or it==args.updates:
            print(*row,flush=True)
            torch.save(actor.state_dict(),dest/f'actor_{it:03}.pt')
    b.close()
    log.close()
    if frames:frames.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default=time.strftime('run_%Y%m%d_%H%M%S'))
    ap.add_argument('--init')
    ap.add_argument('--envs',type=int,default=96)
    ap.add_argument('--updates',type=int,default=192)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--mjlab',action='store_true')
    ap.add_argument('--stairs',action='store_true')
    ap.add_argument('--live',action='store_true')
    ap.add_argument('--focus',action='store_true')
    run(ap.parse_args())
