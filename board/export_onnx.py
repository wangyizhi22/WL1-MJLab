"""Physical outputs match the STM32 shadow function on valid inputs."""
from pathlib import Path
import os,sys,hashlib
board=Path(__file__).resolve().parent
wl=board.parent/'wl1'
sys.path.insert(0,str(wl))
from policy import *
import onnxruntime as ort
import onnx
os.chdir(board)
name,sha=Path('checkpoint.txt').read_text().splitlines()
path=wl/name
assert hashlib.sha256(path.read_bytes()).hexdigest()==sha.split()[-1]
class Physical(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=Actor().load(path)
    def forward(self,x):
        d,f,l,s=self.a(x).unbind(1)
        return torch.stack([(.04*d-.01*f).clamp(-.04,.04),(6.5*l+3*s).clamp(-6.5,6.5),(.04*d+.01*f).clamp(-.04,.04),(6.5*l-3*s).clamp(-6.5,6.5)],1)
v=np.load('vectors.npz')
x=v['x']
out='WL1-physical.onnx'
torch.onnx.export(Physical().eval(),torch.from_numpy(x[:1]),out,input_names=['observation'],output_names=['physical'],opset_version=17,dynamic_axes={'observation':{0:'batch'},'physical':{0:'batch'}},dynamo=False)
onnx.checker.check_model(out)
session=ort.InferenceSession(out,providers=['CPUExecutionProvider'])
err=abs(session.run(None,{'observation':x})[0]-v['y']).max()
print('ONNX vectors',len(x),'max error',err)
assert err<1e-5
