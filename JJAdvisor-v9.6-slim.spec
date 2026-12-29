# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_dynamic_libs, get_package_paths
from pathlib import Path
import cv2

if not hasattr(cv2.dnn, 'readNetFromDarknet'):
    raise RuntimeError('Build with OpenCV 4.x supporting Darknet weights')

ort = Path(get_package_paths('onnxruntime')[1])
notices = [(str(ort / f), 'onnxruntime') for f in ('LICENSE', 'ThirdPartyNotices.txt')]

# Keep the default weights intact. Fall back to both files for unrelated models.
data = Path(SPECPATH) / 'data'
assets = [(str(data), 'data')]
original = (data / 'cards.weights').read_bytes()
base = (data / 'cards-v6.weights').read_bytes()
if len(original) == len(base):
    start = next((i for i,(x,y) in enumerate(zip(original,base)) if x != y), len(base))
    end = len(base)
    while end > start and original[end-1] == base[end-1]:
        end -= 1
    if end - start < len(base) // 2:
        patch = Path(workpath) / 'cards-original.patch'
        patch.write_bytes(start.to_bytes(8, 'little') + original[start:end])
        assets = [(str(p), 'data') for p in data.iterdir() if p.name != 'cards.weights']
        assets.append((str(patch), 'data'))

a = Analysis(
    ['advisor.py'],
    pathex=['upstream'],
    binaries=collect_dynamic_libs('onnxruntime'),
    datas=assets + [('upstream/LICENSE', '.')] + notices,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Offline desktop only. SHA-256 for sample IDs is built into CPython 3.12.
    # Pillow reads PNG samples and renders Tk images. OpenCV opens screenshots.
    excludes=['matplotlib', 'scipy', 'pandas', 'PIL._avif', 'PIL._imagingft',
              'ssl', '_ssl', '_hashlib', 'numpy.f2py', 'pydoc_data',
              'PIL._webp', 'PIL._imagingcms', 'PIL.ImageCms'],
    noarchive=False,
    optimize=0,
)
# Screenshots use OpenCV image codecs. Python CPU inference uses the
# standalone pybind extension, not the separate C/C++ API library.
a.binaries = [entry for entry in a.binaries
              if not Path(entry[0]).name.lower().startswith('opencv_videoio_ffmpeg')
              and Path(entry[0]).name.lower() != 'onnxruntime.dll']
if not any(Path(src).parent.resolve() == Path(cv2.__file__).parent.resolve()
           and Path(src).suffix == '.pyd' for _,src,_ in a.binaries):
    raise RuntimeError('Packaged OpenCV differs from the build interpreter')
# Prevent a different Python distribution from losing sample hashing.
import sys
if '_sha2' not in sys.builtin_module_names:
    raise RuntimeError('Slim build requires built-in SHA-256 support')
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='JJAdvisor-v9.6-slim',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
