import collections, io, pickle, zipfile
from pathlib import Path
import numpy as np

# Only allow the three storage constructors in the pinned WP state dictionaries.
class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        return {('collections','OrderedDict'):collections.OrderedDict,
                ('torch','FloatStorage'):np.float32,
                ('torch._utils','_rebuild_tensor_v2'):tensor}[module,name]

    def persistent_load(self, ref):
        return np.frombuffer(z.read('archive/data/'+ref[2]), np.float32)

def tensor(data, offset, shape, stride, *_):
    a = data[offset:offset+np.prod(shape)].reshape(shape)
    assert tuple(i//4 for i in a.strides) == stride
    return a

Path('data').mkdir(exist_ok=True)
for path in Path('upstream/baselines/douzero_WP').glob('*.ckpt'):
    with zipfile.ZipFile(path) as z:
        weights = Reader(io.BytesIO(z.read('archive/data.pkl'))).load()
        np.savez('data/'+path.stem+'.npz', **weights)
        print(path.stem,len(weights))

