"""Optional STEP interference check using local files only, mm. Run with gmsh and numpy."""
import gmsh as g
import csv
from pathlib import Path
import numpy as np
def pose(deg):
    a=np.array([15.,20.])
    t=np.deg2rad(deg)
    d=40*np.array([np.cos(t),-np.sin(t)])
    v=d-a;r=np.linalg.norm(v)
    f=(40**2-20**2+r*r)/(2*r)
    b=a+(f*v+np.sqrt(40**2-f*f)*np.array([-v[1],v[0]]))/r
    return d+2.5*(d-b),np.arctan2(*(b-d)[::-1])
def overlap(deg):
    g.clear()
    o=g.model.occ
    case=o.importShapes('CAD/01.step')
    o.rotate(case,0,0,0,1,1,1,2*np.pi/3)
    o.translate(case,17,0,8.17)
    shaft=[(3,o.addCylinder(0,41,0,0,20,0,5))]
    mid,ang=pose(deg)
    row=[deg,*mid]
    for i in (4,5):
        part=o.importShapes(f'CAD/{i:02}.step')
        o.rotate(part,0,0,0,1,0,0,np.pi)
        o.rotate(part,0,0,0,0,1,0,-ang)
        o.translate(part,mid[0],57,mid[1])
        for ref in (case,shaft):
            intersection,_=o.intersect(o.copy(part),o.copy(ref))
            row.append(sum(o.getMass(dim,tag) for dim,tag in intersection if dim==3))
    # 02 driven arm and 03 upper link are mounted on the same side.
    arm=o.importShapes('CAD/02.step')
    o.rotate(arm,0,0,0,0,1,0,np.deg2rad(deg))
    o.translate(arm,0,57,0)
    upper=o.importShapes('CAD/03.step')
    u=mid+70*np.array([np.cos(ang),np.sin(ang)])-np.array([15,20])
    o.rotate(upper,0,0,0,1,0,0,np.pi/2)
    o.rotate(upper,0,0,0,0,1,0,-np.arctan2(u[1],u[0]))
    o.translate(upper,15,63,20)
    common,_=o.intersect(arm,upper)
    row.append(sum(o.getMass(d,t) for d,t in common if d==3))
    return row
if __name__=='__main__':
    g.initialize()
    g.option.setNumber('General.Terminal',0)
    Path('brace').mkdir(exist_ok=True)
    with open('brace/interference.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['drive_deg','wheel_x_mm','wheel_z_mm','case_04_mm3','proxy_shaft_04_mm3','case_05_mm3','proxy_shaft_05_mm3','arm_02_upper_03_mm3'])
        for deg in (32.65,11.19,60,62,64,65,66,68,70,72,77,10,6,5,4,3,2,1,0,-5,-10,-12,-14,-16,-18,-20,-21,-22,-23,-24,-24.3,-25,-26):
            row=overlap(deg)
            print(np.round(row,3),flush=True)
            wr.writerow(row);f.flush()
    g.finalize()
