"""Build only. Convert FPDou checkpoints/final/*_weights.ckpt from build/ to ONNX."""
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn


HASHES = {
    'landlord': '2ed2466cd7828b173090c8135a211612f85b790c34fb86875e9b1baa5e8e827f',
    'landlord_down': '1e92c06ca9e97e678e8d14a5f45f71cb9a232ca8fc08b7605b700f9e1f772c8d',
    'landlord_up': 'e8e30f8f5c3603939932aca29ba281884b939251d59bd07c2304c3103c96fba1',
}


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

    def forward(self, x):
        y = self.bn1(self.conv1(x)).relu()
        return (x + self.bn2(self.conv2(y))).relu()


class WinRate(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(69, 64, 1, padding=2)
        self.residual_layers = nn.Sequential(*(Block() for _ in range(5)))
        self.conv2 = nn.Conv2d(64, 2, 1)
        self.bn = nn.BatchNorm2d(2)
        self.fc = nn.Linear(304, 8)
        self.register_buffer('score', torch.tensor([-4., -3., -2., -1., 1., 2., 3., 4.]))

    def forward(self, x):
        features = self.bn(self.conv2(self.residual_layers(self.conv1(x))))
        return self.fc(features.flatten(1)).softmax(1)[:, 4:].sum(1)


@torch.no_grad()
def export(role, digest):
    path = Path('build') / f'{role}_weights.ckpt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected checkpoint for {role}')
    model = WinRate().eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    x = torch.randint(0, 2, (7, 69, 4, 15)).float()
    target = Path('data') / f'fpdou_{role}.onnx'
    torch.onnx.export(model, x, str(target), opset_version=17, dynamo=False,
                      input_names=['x'], output_names=['win'],
                      dynamic_axes={'x': {0: 'actions'}, 'win': {0: 'actions'}})
    session = ort.InferenceSession(str(target), providers=['CPUExecutionProvider'])
    for sample in (x, x[:1]):
        actual = session.run(None, {'x': sample.numpy()})[0]
        np.testing.assert_allclose(actual, model(sample).numpy(), atol=1e-5)
    print(role, 'OK')


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(2)
    for name, digest in HASHES.items():
        export(name, digest)
