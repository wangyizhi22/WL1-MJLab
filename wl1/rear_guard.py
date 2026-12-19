"""What-if only. Passive rear skid/roller with nominal 8 g. Not part of the WL1 BOM."""
from skills import *
from v12 import ET,vec
def guard(step=0,length=.080,down=.026,visual=False):
    root=ET.fromstring(scene(step,visual,extra=.008,dx=-.008*(length*.60)/.3355))
    base=root.find(".//body[@name='base']")
    for k in [-1,1]:
        ET.SubElement(base,'geom',type='capsule',size='.003',fromto=vec([-.005,k*.028,0,-length,k*.028,-down]),material='gold',contype='1',conaffinity='2')
        ET.SubElement(base,'geom',type='sphere',size='.008',pos=vec([-length,k*.028,-down]),material='rubber',contype='1',conaffinity='2',friction='.08 .001 .0001')
    return ET.tostring(root,encoding='unicode')
def test(actor,length,down,n=16):
    b=Batch(n,factory=guard,length=length,down=down)
    b.reset(np.ones(n,bool),np.linspace(-.20,-.04,n))
    for i in range(195):
        u=np.zeros((n,4))
        u[:,1::2]=40*(0-b.s[:,[8,12]])+.60
        b.advance(u)
    p0=angle(b.s)
    resting=(abs(p0)>.20)&(abs(b.s[:,20])<.08)&(abs(b.s[:,16])<.03)
    late=0
    for i in range(280):
        b.advance(act(actor,b))
        if i>210:late=np.maximum(late,abs(angle(b.s)))
    ok=resting&(late<.1)&(abs(b.s[:,16])<.06)
    print(length,down,np.degrees(p0).mean().round(1),resting.sum(),ok.sum(),flush=True)
    b.close()
if __name__=='__main__':
    a=Actor().load('blind_20261219_113157/actor_192.pt')
    for l in [.06,.085,.11]:
        for down in [.024,.038,.05]:test(a,l,down)
