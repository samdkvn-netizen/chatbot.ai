# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6+ onedir spec cho Berry AI (v0.1 Beta).

Công tắc cấu hình qua biến môi trường:
- BERRY_INCLUDE_OPENCV=1 : đóng gói kèm OpenCV cho tính năng camera (mặc định 0 để tiết kiệm ~126 MB).
- BERRY_BUNDLE_MODELS=1  : đóng gói kèm models/tts và models/stt nếu có trên đĩa (mặc định 0).
"""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve()

INCLUDE_OPENCV = os.environ.get("BERRY_INCLUDE_OPENCV", "0") == "1"
BUNDLE_MODELS = os.environ.get("BERRY_BUNDLE_MODELS", "0") == "1"

datas = []
binaries = []
hiddenimports = [
    "pypdf",
    "docx",
    "openpyxl",
    "ollama",
    "onnxruntime",
    "cryptography",
    "pyaudio",
    "win32com.client",
    "win32crypt",
    "pythoncom",
]

# Tài liệu pháp lý & cấu hình mẫu luôn đi kèm
for rel_file in ("LICENSE", "THIRD_PARTY_LICENSES.txt", ".env.example"):
    fp = ROOT / rel_file
    if fp.is_file():
        datas.append((str(fp), "."))

# Tài nguyên nhỏ trong models/speaker và models/wake (nếu tồn tại)
for subdir in ("speaker", "wake"):
    src_dir = ROOT / "models" / subdir
    if src_dir.is_dir():
        datas.append((str(src_dir), f"models/{subdir}"))

# Tùy chọn gom model TTS / STT nặng (~124 MB)
if BUNDLE_MODELS:
    for subdir in ("tts", "stt"):
        src_dir = ROOT / "models" / subdir
        if src_dir.is_dir():
            datas.append((str(src_dir), f"models/{subdir}"))

# Thu thập dữ liệu & DLL runtime cho piper / espeak-ng, onnxruntime, vosk
for pkg_name in ("piper", "onnxruntime"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg_name)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception:
        pass

# Vosk: ưu tiên gói cài trong .venv, fallback thư mục vendor/vosk trên máy dev
vosk_collected = False
try:
    v_datas, v_bins, v_hidden = collect_all("vosk")
    if v_datas or v_bins or v_hidden:
        datas += v_datas
        binaries += v_bins
        hiddenimports += v_hidden
        vosk_collected = True
except Exception:
    pass

if not vosk_collected:
    vendor_vosk = ROOT / "vendor" / "vosk"
    if vendor_vosk.is_dir():
        datas.append((str(vendor_vosk), "vendor/vosk"))

excludes = [
    "sympy",
    "mpmath",
    "tkinter",
    "unittest",
    "pytest",
    "PyMuPDF",
    "fitz",
    "tests",
    "scripts",
    "tools",
]
if not INCLUDE_OPENCV:
    excludes.extend(["cv2", "opencv-python", "skimage"])

a = Analysis(
    [str(ROOT / "berry_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Berry",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Berry",
)
