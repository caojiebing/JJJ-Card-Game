"""Build only. Place the pinned PerfectDou models.py and checkpoints in build/resnet."""
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

src=Path('build/resnet')
if hashlib.sha256((src/'models.py').read_bytes()).hexdigest()!='aa7ffbd226898be781dbfe2c99bf425080e710e5f7fea6c1368fdaffea257ce8':
    raise ValueError('Unexpected model source')
sys.path.insert(0,str(src.resolve()))
from models import ResnetModel

class Export(ResnetModel):
    def forward(self,z,x):
        return super().forward(z,x,return_value=True)['values']

torch.manual_seed(42)
torch.set_num_threads(2)
for role,blob in [('landlord','b63e0cc0f0a4fec9a3b318d457ff6f58fadbce21'),
                  ('landlord_down','84245db78d4199a1685a80c1e47314e2130f9899'),
                  ('landlord_up','6556b884a5253518c0fa4dacb7b142f99ba74818')]:
    path=src/'weights'/(role+'.ckpt')
    raw=path.read_bytes()
    if hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest()!=blob:
        raise ValueError(role)
    model=Export().eval()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    z=torch.randint(-1,2,(7,40,54)).float()
    x=torch.ones((7,15))
    with torch.no_grad():
        np.savez(src/(role+'.npz'),z=z.numpy(),x=x.numpy(),y=model(z,x).numpy())
        torch.onnx.export(model,(z,x),'data/resnet_'+role+'.onnx',
            opset_version=17,dynamo=False,input_names=['z','x'],output_names=['values'],
            dynamic_axes={k:{0:'actions'} for k in ('z','x','values')})
    print(role, 'OK')
