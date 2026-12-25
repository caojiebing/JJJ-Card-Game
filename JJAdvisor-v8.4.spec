# -*- mode: python ; coding: utf-8 -*-


import ssl
import cv2
if not hasattr(cv2.dnn, "readNetFromDarknet"):
    raise RuntimeError("Install opencv-python==4.11.0.86 before packaging")
from pathlib import Path

# This Python distribution loads its CA exclusion list beside ssl.py.
pem = Path(ssl.__file__).with_name('codex-rejected-cas.pem')
tls_data = [(str(pem), '.')] if pem.is_file() else []

a = Analysis(
    ['advisor.py'],
    pathex=['upstream'],
    binaries=[],
    datas=[('data', 'data'), ('upstream/LICENSE', '.')] + tls_data,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'scipy', 'pandas'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='JJAdvisor-v8.4',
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
