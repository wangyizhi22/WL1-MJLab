from pathlib import Path
import sys,os,hashlib
board=Path(__file__).resolve().parent
wl=board.parent/'wl1'
sys.path.insert(0,str(wl))
from policy import *
os.chdir(board)
path=wl/sys.argv[1]
actor=Actor().load(path)
assert [tuple(actor.res[i].weight.shape) for i in [0,2,4]]==[(64,12),(64,64),(4,64)]
with open('weights.inc','w') as f:
    def dump(name,arr):
        values=arr.detach().numpy().flatten()
        assert np.isfinite(values).all()
        f.write('static const float '+name+'[]={\n')
        for i in range(0,len(values),8):
            f.write(','.join(f'{v:.9e}f' for v in values[i:i+8])+',\n')
        f.write('};\n')
    for suffix,layer in zip(['s','1','2','3'],[actor.skip,actor.res[0],actor.res[2],actor.res[4]]):
        dump('w'+suffix,layer.weight)
        dump('b'+suffix,layer.bias)
    dump('bias0',actor.res(torch.zeros(1,12)))
rng=np.random.default_rng(726)
x=rng.uniform(-1,1,(128,12)).astype('float32')
x[:8]=0
x[8:32]*=.05
y=controls(actor(torch.from_numpy(x))).astype('float32')
np.savez('vectors.npz',x=x,y=y)
Path('checkpoint.txt').write_text(path.relative_to(wl).as_posix()+'\nSHA256 '+hashlib.sha256(path.read_bytes()).hexdigest()+'\n')
print('net parameters',sum(p.numel() for p in actor.parameters()))
