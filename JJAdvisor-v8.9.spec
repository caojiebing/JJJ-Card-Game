# -*- mode: python ; coding: utf-8 -*-
import ssl
from pathlib import Path

# Some Python distributions load a rejection list beside ssl.py on every TLS connection.
rejected_cas = Path(ssl.__file__).with_name('codex-rejected-cas.pem')
tls_data = [(str(rejected_cas), '.')] if rejected_cas.is_file() else []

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
    name='JJAdvisor-v8.9',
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
