# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_dynamic_libs, get_package_paths
from pathlib import Path

ort = Path(get_package_paths('onnxruntime')[1])
notices = [(str(ort / f), 'onnxruntime') for f in ('LICENSE', 'ThirdPartyNotices.txt')]

a = Analysis(
    ['advisor.py'],
    pathex=['upstream'],
    binaries=collect_dynamic_libs('onnxruntime'),
    datas=[('data', 'data'), ('upstream/LICENSE', '.')] + notices,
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
    name='JJAdvisor-v9.5',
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
