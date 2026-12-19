"""MJLab simulation adapter for the same WL1 PPO task. Uses a CUDA physics batch."""
import torch
from sim import Batch, mj, np, xml
import warp as wp
from mjlab.sim.sim import Simulation, SimulationCfg, MujocoCfg
from importlib.metadata import version

class GpuBatch(Batch):
    def __init__(self,n,step=0,**physics):
        self.n=n
        factory=physics.pop('factory',xml)
        self.m=mj.MjModel.from_xml_string(factory(step,**physics))
        cfg=SimulationCfg(mujoco=MujocoCfg(iterations=12),nconmax=16,njmax=80)
        self.engine=Simulation(num_envs=n,cfg=cfg,model=self.m,device='cuda:0')
        self.s=np.zeros((n,30))
        self.reset(np.ones(n,bool),np.zeros(n))
    def advance(self,u):
        d=self.engine.wp_data
        # Copies also propagate explicit episode resets and test impulses.
        with wp.ScopedDevice('cuda:0'):
            wp.to_torch(d.qpos).copy_(torch.as_tensor(self.s[:,1:16]))
            wp.to_torch(d.qvel).copy_(torch.as_tensor(self.s[:,16:]))
            wp.to_torch(d.qacc_warmstart).zero_()
            wp.to_torch(d.ctrl).copy_(torch.as_tensor(u))
            torch.cuda.synchronize()
            for _ in range(5):
                self.engine.step()
            wp.synchronize()
            self.s[:,0]+=.01
            self.s[:,1:16]=wp.to_torch(d.qpos).cpu().numpy()
            self.s[:,16:]=wp.to_torch(d.qvel).cpu().numpy()
            sensors=wp.to_torch(d.sensordata).cpu().numpy()
            self.clear=sensors[:,[2,5]].min(1)-.022
            self.com=sensors[:,8]
            if not np.isfinite(self.s).all():raise FloatingPointError('MJLab nonfinite state')
    def close(self):
        del self.engine

if __name__=='__main__':
    from policy import Actor,obs,controls
    from sim import sensors as measure
    print(version('mjlab'),torch.__version__,torch.cuda.get_device_name(0),flush=True)
    actor=Actor().load('policy.pt')
    b=GpuBatch(128)
    b.reset(np.ones(b.n,bool),np.linspace(-.07,.07,b.n))
    with torch.no_grad():
        for i in range(150):
            b.advance(controls(actor(obs(b.s,np.zeros((128,3))))))
    p,_,v,_,_,_=measure(b.s)
    print('WL1 128 worlds x 750 physics steps | peak final tilt',abs(p).max(),'max speed',abs(v).max(),'base z',b.s[:,3].mean(),flush=True)
    assert abs(p).max()<.1 and b.s[:,3].min()>.06 and abs(v).max()<.1
    b.close()
