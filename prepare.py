import collections, io, pickle, zipfile
from pathlib import Path
import numpy as np

# Only allow the three storage constructors in the DouZero state dictionaries.
class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        return {('collections','OrderedDict'):collections.OrderedDict,
                ('torch','FloatStorage'):np.float32,
                ('torch._utils','_rebuild_tensor_v2'):tensor}[module,name]

    def persistent_load(self, ref):
        return np.frombuffer(self.archive.read('archive/data/'+ref[2]), np.float32)

def tensor(data, offset, shape, stride, *_):
    a = data[offset:offset+np.prod(shape)].reshape(shape)
    assert tuple(i//4 for i in a.strides) == stride
    return a

def read_weights(path):
    with zipfile.ZipFile(path) as archive:
        reader=Reader(io.BytesIO(archive.read('archive/data.pkl')))
        reader.archive=archive
        return reader.load()


if __name__=='__main__':
    Path('data').mkdir(exist_ok=True)
    for path in Path('upstream/baselines/douzero_WP').glob('*.ckpt'):
        weights=read_weights(path)
        np.savez('data/'+path.stem+'.npz', **weights)
        print(path.stem,len(weights))
