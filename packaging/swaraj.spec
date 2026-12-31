# -*- mode: python ; coding: utf-8 -*-
# Build with: pyinstaller packaging/swaraj.spec  (from the project folder)
import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

root = os.path.abspath(os.path.join(SPECPATH, ".."))
datas = collect_data_files("piper_tts", excludes=["train/**"]) + collect_data_files("onnx_asr") + copy_metadata("onnx-asr") + [
    (os.path.join(root, "swaraj", "models.json"), "swaraj"),
    (os.path.join(root, "swaraj", "swaraj.ico"), "swaraj"),
]

a = Analysis(
    [os.path.join(root, "run.py")],
    pathex=[root],
    binaries=collect_dynamic_libs("piper_tts"),
    datas=datas,
    hiddenimports=["piper_tts.espeakbridge"],
    excludes=["matplotlib", "pytest", "torch", "onnx", "sympy", "IPython", "PIL", "setuptools"],
)
pyz = PYZ(a.pure)
icon = os.path.join(root, "swaraj", "swaraj.ico")
window = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Swaraj", console=False, icon=icon, upx=False)
console = EXE(pyz, a.scripts, [], exclude_binaries=True, name="swaraj-cli", console=True, icon=icon, upx=False)
COLLECT(window, console, a.binaries, a.datas, name="Swaraj", upx=False)
