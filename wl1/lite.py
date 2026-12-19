import numpy as np, fast_simplification as fs
from pathlib import Path
typ=np.dtype([('n','3f4'),('p','(3,3)f4'),('attr','u2')])
for i,num in enumerate([1750,420,420,650,440,120,400,120],1):
    f=Path(f'CAD/{i:02}.stl')
    a=np.fromfile(f,dtype=typ,offset=84)
    v,idx=np.unique(a['p'].reshape(-1,3),axis=0,return_inverse=True)
    v,t=fs.simplify(v.astype('float64'),idx.reshape(-1,3).astype('int32'),target_count=num)
    data=np.zeros(len(t),dtype=typ)
    data['p']=v[t]
    normals=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])
    data['n']=normals/np.maximum(1e-9,np.linalg.norm(normals,axis=1,keepdims=True))
    Path(f'CAD/lite{i:02}.stl').write_bytes(bytes(80)+len(t).to_bytes(4,'little')+data.tobytes())
