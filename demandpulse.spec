# Builds dist/DemandPulse: python run.py --exe
from PyInstaller.utils.hooks import collect_submodules

a = Analysis(
    ["scripts/launch.py"],
    pathex=["."],
    datas=[("demandpulse/assets", "demandpulse/assets"), ("demandpulse/samples/*.csv", "demandpulse/samples"), ("demandpulse/samples/*.gz", "demandpulse/samples")],
    hiddenimports=collect_submodules("sklearn.ensemble"),
    excludes=["tkinter", "matplotlib", "pytest", "IPython", "PySide6.QtQml", "PySide6.QtQuick"],
)
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="DemandPulse", console=False, icon="demandpulse/assets/logo.ico")
coll = COLLECT(exe, a.binaries, a.datas, name="DemandPulse")
