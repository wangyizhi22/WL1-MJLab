"""WL1 closed-chain model; dimensions in SI. Geometry adapted from lk888l (MIT)."""
import numpy as np
import mujoco as mj
from pathlib import Path

def fk(t):
    a=np.array([.015,.020])
    d=.04*np.array([np.cos(t),-np.sin(t)])
    v=d-a
    r=np.linalg.norm(v)
    f=(.04**2-.02**2+r*r)/(2*r)
    b=a+(f*v+np.sqrt(.04**2-f*f)*np.array([-v[1],v[0]]))/r
    return a,b,d,d+2.5*(d-b)

def ik(mm):
    lo,hi=0,1.16
    for _ in range(30):
        t=(lo+hi)/2
        if -fk(t)[-1][1]*1000<mm: lo=t
        else: hi=t
    return t
T=ik(61.5)
LOW,HIGH=ik(44.5)-T,ik(78.5)-T
def xyz(a):
    return f'{a[0]} 0 {a[1]}'
def xml(step=0,track=.144,mu=.92,extra=0,dx=0,dz=0,servo=1,torque=1):
    a,b,d,w=fk(T)
    legs=eq=motors=''
    for side,k in [('L',1),('R',-1)]:
        y=k*(track/2-.012)
        legs+=f"""
        <body name="drive{side}" pos="0 {y} 0">
          <joint name="servo{side}" range="{LOW} {HIGH}" armature=".00032"/>
          <geom type="capsule" fromto="0 0 0 {xyz(d)}" size=".004" mass=".009" material="gold"/>
          <body name="shin{side}" pos="{xyz(d)}">
            <joint name="elbow{side}"/>
            <geom type="capsule" fromto="{xyz(b-d)} {xyz(w-d)}" size=".0045" mass=".015" material="teal"/>
            <geom type="cylinder" pos="0 0 0" euler="1.570796 0 0" size=".006 .006" mass=".002"/>
            <geom type="box" pos="{w[0]-d[0]} {-k*.013} {w[1]-d[1]}" size=".006 .017 .005" mass=".012" material="gold"/>
            <body name="hub{side}" pos="{w[0]-d[0]} {k*.012} {w[1]-d[1]}">
              <joint name="wheel{side}" damping="{.00063662*torque}" armature=".000012"/>
              <geom name="tire{side}" type="sphere" size=".022" mass=".0163" contype="1" conaffinity="2" rgba="0 0 0 0" group="3"/>
              <geom type="cylinder" size=".022 .007" euler="1.570796 0 0" material="rubber"/>
              <geom type="cylinder" size=".014 .0075" euler="1.570796 0 0" material="teal"/>
              <geom type="box" size=".012 .008 .0014" material="gold"/>
            </body>
          </body>
        </body>
        <body name="upper{side}" pos="{a[0]} {y} {a[1]}">
          <joint name="pivot{side}"/>
          <geom type="capsule" fromto="0 0 0 {xyz(b-a)}" size=".003" mass=".006"/>
        </body>"""
        eq+=f'<connect body1="upper{side}" body2="shin{side}" anchor="{xyz(b-a)}" solref=".004 1" solimp=".98 .999 .001"/>'
        motors+=f'<motor joint="wheel{side}" gear="{torque}" ctrlrange="-.04 .04"/><velocity joint="servo{side}" kv=".12" ctrlrange="{-6.5*servo} {6.5*servo}" forcerange="{-.65*servo} {.65*servo}"/>'
    box='' if not step else f'<geom name="curb" type="box" size=".10 .40 {step/2}" pos=".43 0 {step/2}" contype="2" conaffinity="1" rgba=".92 .36 .08 1"/>'
    return f"""<mujoco model="WL1">
    <compiler angle="radian"/>
    <option timestep=".002" integrator="implicitfast" iterations="12" tolerance="1e-8"/>
    <visual><global azimuth="126" elevation="-17" offwidth="960" offheight="540"/><headlight ambient=".48 .48 .48"/></visual>
    <asset><texture type="skybox" builtin="gradient" rgb1=".11 .18 .27" rgb2=".49 .61 .71" width="256" height="256"/>
      <material name="teal" rgba=".04 .58 .53 1"/><material name="gold" rgba="1 .61 .11 1"/>
      <material name="rubber" rgba=".06 .08 .12 1"/>
      <texture name="grid" type="2d" builtin="checker" rgb1=".23 .3 .38" rgb2=".30 .38 .47" width="256" height="256"/>
      <material name="floor" texture="grid" texrepeat="5 5" texuniform="true"/>
    </asset>
    <default>
      <joint type="hinge" axis="0 1 0" damping=".0004" armature=".000004"/>
      <geom contype="0" conaffinity="0" mass="0"  friction="{mu} .001 .0001" condim="3" solref=".005 1"/>
    </default>
    <worldbody>
    <light pos=".4 -.4 1"/>
    <geom type="plane" size="0 0 .05" material="floor" contype="2" conaffinity="1"/>
    {box}
    <body name="base" pos="0 0 .08355">
      <freejoint/>
      <inertial pos="{-.000442+dx} 0 {-.004+dz}" mass="{.3275+extra}" diaginertia="{.00041*(1+extra/.3275)} {.00032*(1+extra/.3275)} {.00054*(1+extra/.3275)}"/>
      <geom name="case" type="box" size=".039 .048 .018" pos="0 0 -.004" material="rubber" contype="1" conaffinity="2"/>
      <geom type="box" size=".035 .045 .003" pos="0 0 .016" material="teal"/>
      <geom type="box" size=".009 .022 .004" pos="-.009 0 .022"/>
      <geom type="box" size=".003 .038 .004" pos=".036 0 .012" material="gold"/>
      {legs}
    </body></worldbody>
    <equality>{eq}</equality><actuator>{motors}</actuator><sensor><framepos objtype="body" objname="hubL"/><framepos objtype="body" objname="hubR"/><subtreecom body="base"/></sensor></mujoco>"""

if __name__=='__main__':
    m=mj.MjModel.from_xml_string(xml())
    print(T,LOW,HIGH,m.body_mass.sum(),m.nq,m.nv,m.nu)
    Path('WL1.xml').write_text(xml())
