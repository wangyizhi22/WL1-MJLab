"""A pitch-triggered get-up controller with abort states for unsupported falls."""
from motion import *
class Auto:
    def __init__(self,n):
        self.time=np.full(n,-1)
        self.done=np.zeros(n,bool)
        self.blocked=np.zeros(n,bool)
        self.plan=np.tile(np.load('front.npy'),(n,1,1))
    def step(self,actor,b):
        p=angle(b.s)
        t=self.time
        self.blocked|=(p<-.70)|(abs(2*(b.s[:,4]*b.s[:,5]+b.s[:,6]*b.s[:,7]))>np.sin(.65))|((p>.70)&self.done)
        t[(t<0)&(p>.70)&~self.blocked]=0
        u=act(actor,b)
        u[(t>=0)&(t<110)]=0
        waiting=(t>=110)&(t<205)
        u[waiting]=reset_pose(b,.13)[waiting]
        self.blocked|=(t==205)&((abs(p-1.28)>.14)|(abs(b.s[:,20])>.2))
        playing=(t>=205)&(t<280)
        if playing.any():
            wheel,leg=self.plan[np.arange(b.n),np.clip((t-205)//5,0,14)].T
            c=np.stack([wheel*.04,leg*6.5,wheel*.04,leg*6.5],1)
            pos=b.s[:,[8,12]]
            c[:,1::2]=np.clip(c[:,1::2],44*(-.35-pos),44*(.46-pos))
            u[playing]=c[playing]
        self.done|=t>=280
        u[self.blocked]=0
        t[t>=0]+=1
        return u
def check(actor,rate):
    b=Batch(len(rate),factory=scene)
    auto=Auto(b.n)
    peak=0
    late=0
    limit=0
    for t in range(640):
        if t==75:b.s[:,20]+=rate
        b.advance(auto.step(actor,b))
        peak=np.maximum(peak,abs(angle(b.s)))
        limit=np.maximum(limit,((b.s[:,[8,12]]<-.374663)|(b.s[:,[8,12]]>.48438)).any(1))
        if t>=540:late=np.maximum(late,abs(angle(b.s)))
    ok=auto.done&~auto.blocked&(peak>1.0)&(late<.13)&(abs(b.s[:,16])<.06)&(limit==0)
    b.close()
    return ok,auto.done,auto.blocked,peak,late,limit
if __name__=='__main__':
    a=Actor().load('stairs.pt')
    rates=np.arange(4,21,.5)
    result=check(a,rates)
    for row in zip(rates,*result):print(*(round(float(i),3) for i in row))
