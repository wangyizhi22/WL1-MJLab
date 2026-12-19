"""WL1 V1.2, SI units, CAD display plus primitive collision proxies."""
from model import xml,fk,T
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
import mujoco as mj
def vec(a):return ' '.join(map(str,a))
def scene(height=0,visual=False,depth=.22,**kw):
    root=ET.fromstring(xml(**kw))
    world=root.find('worldbody')
    base=world.find('body')
    def body(name):return root.find(f".//body[@name='{name}']")
    asset=root.find('asset')
    cad=visual and all(Path(f'CAD/{i:02}.stl').exists() for i in range(1,9))
    if cad:
        for i in range(1,9):
            ET.SubElement(asset,'mesh',name=f'p{i}',file=f'CAD/{i:02}.stl',scale='.001 .001 .001')
    def part(b,i,position,x,y,mat):
        if cad: ET.SubElement(b,'geom',type='mesh',mesh=f'p{i}',mass='0',pos=vec(position),xyaxes=vec([*x,*y]),material=mat)
    def proxy(b,kind='box',**attributes):
        ET.SubElement(b,'geom',type=kind,contype='1',conaffinity='2',rgba='0 0 0 0',group='3',**attributes)
    for g in base.findall('geom'):base.remove(g)
    # CAD body side pivot at Z=-2, Y=11.83 mm. Pivot A in WL1 coordinates is (15,20).
    X,Y,Z=np.eye(3)
    part(base,1,[.017,0,.00817],Y,Z,'teal')
    proxy(base,name='case',pos='.017 0 .00817',size='.02765 .0492 .0201')
    part(base,7,[.017,0,-.01193],Y,X,'rubber')
    part(base,8,[.017,0,-.0457],Y,Z,'teal')
    proxy(base,name='bottom',pos='.017 0 -.02943',size='.020 .025 .0175')
    a,b,d,w=fk(T)
    def flat(v):return np.array([v[0],0,v[1]])/np.linalg.norm(v)
    if visual:
        def decorative(b,kind,p,size,mat):
            ET.SubElement(b,'geom',type=kind,mass='0',pos=vec(p),size=size,material=mat,euler=('1.570796327 0 0' if kind=='cylinder' else '0 0 0'))
        decorative(base,'box',[.017,0,.0275],'.024 .043 .001','rubber')
        decorative(base,'box',[.017,0,.042],'.009 .014 .001','teal')
        decorative(base,'box',[.017,0,.044],'.004 .004 .001','rubber')
    for side,k in [('L',1),('R',-1)]:
        if visual:
            decorative(base,'box',[.011,k*.028,.003],'.019 .009 .018','rubber')
            decorative(base,'cylinder',[0,k*.051,0],'.005 .010','rubber')
            decorative(base,'cylinder',[.015,k*.051,.020],'.006 .010','rubber')
            for v in [b-d,np.zeros(2)]:
                decorative(body('shin'+side),'cylinder',[v[0],0,v[1]],'.003 .007','rubber')
        part(base,6,[.017,k*.009,.02827],X,Z,'gold')
        for tag in ['drive','upper','shin']:
            link=body(tag+side)
            for g in link.findall('geom'):
                g.set('rgba','0 0 0 0')
                if g.get('type')=='capsule':
                    g.set('contype','1')
                    g.set('conaffinity','2')
                    g.set('size','.006')
        part(body('drive'+side),2,-k*Y*.003,flat(d),k*Y,'gold')
        part(body('upper'+side),3,k*Y*.003,flat(b-a),np.cross(-k*Y,flat(b-a)),'gold')
        for i in [4,5]:
            part(body('shin'+side),i,[w[0]-d[0],-.003*k,w[1]-d[1]],flat(b-d),-k*Y,'teal')
        proxy(body('shin'+side),'sphere',size='.0125',pos=vec([w[0]-d[0],-.009*k,w[1]-d[1]]))
    if visual and not cad:
        # Only change rendering. Contact geometry and inertial properties stay fixed.
        for g in base.iter('geom'):
            if g.get('rgba')=='0 0 0 0' and g.get('name') not in ('tireL','tireR'):
                g.attrib.pop('rgba')
                g.attrib.pop('group',None)
                if not g.get('material'):
                    g.set('material','rubber' if g.get('name')=='bottom' else 'teal')
    if height:
        # Three separate risers with a long landing beyond. Plane is at the lowest elevation.
        plane=world.find("geom[@type='plane']")
        plane.set('pos',vec([0,0,min(height*3,0)]))
        for j in (range(1,4) if height>0 else range(3)):
            left=.33+(j-1)*depth if j else -1.5
            right=.33+j*depth if j!=3 else 3.
            z=j*height
            bottom=min(height*3,0)-.012
            ET.SubElement(world,'geom',type='box',name=f'step{j}',pos=vec([(left+right)/2,0,(z+bottom)/2]),size=vec([(right-left)/2,.45,(z-bottom)/2]),contype='2',conaffinity='1',rgba=('.87 .35 .10 1' if j%2 else '.94 .57 .14 1'))
    return ET.tostring(root,encoding='unicode')
if __name__=='__main__':
    for name,h in [('flat',0),('up',.008),('down',-.008)]:
        path=Path(f'wl1_{name}.xml')
        path.write_text(scene(h,True))
        m=mj.MjModel.from_xml_path(str(path))
        print(name,m.nmesh,m.body_mass.sum(),m.nq)
