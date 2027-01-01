"""Starts DemandPulse. The first start creates its own Python environment in .venv and installs what is needed.

python run.py                 open the app
python run.py sales.csv       open the app with a file
python run.py --test          run the tests
python run.py --exe           build a program that runs without Python (dist/DemandPulse)
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def call(*command) -> int:
    return subprocess.call([str(c) for c in command], cwd=ROOT)


def prepare(dev: bool) -> None:
    req = ROOT / ("requirements-dev.txt" if dev else "requirements.txt")
    version = f"{sys.version_info[0]}.{sys.version_info[1]}\n"
    base = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    want = {VENV / ".ready": version + base, VENV / ".ready-dev": version + base + (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")}
    mark = VENV / (".ready-dev" if dev else ".ready")
    done = [m for m, s in want.items() if m.exists() and m.read_text(encoding="utf-8") == s]
    if PY.exists() and (mark in done or (not dev and done)):  # the larger set contains the smaller one
        return
    fresh = not PY.exists() or not any(m.exists() and m.read_text(encoding="utf-8").startswith(version) for m in want)
    if fresh:
        print("Creating a Python environment")
        if call(sys.executable, "-m", "venv", "--clear", VENV):
            sys.exit("The environment could not be created. On Linux, install the package python3-venv first.")
    print("Installing packages. This happens once and takes a few minutes.")
    if call(PY, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", req):
        sys.exit("The packages could not be installed. Check the internet connection and start again.")
    mark.write_text(want[mark], encoding="utf-8")


def main() -> int:
    if sys.version_info < (3, 11):  # noqa: UP036
        sys.exit("DemandPulse needs Python 3.11 or newer.")
    args = sys.argv[1:]
    dev = "--test" in args or "--exe" in args
    prepare(dev)
    if "--test" in args:
        return call(PY, "-m", "pytest", "-q")
    if "--exe" in args:
        return call(PY, "-m", "PyInstaller", "--noconfirm", "demandpulse.spec")
    files = [str(Path(a).resolve()) for a in args if not a.startswith("-")]
    return call(PY, "-m", "demandpulse", *files)


if __name__ == "__main__":
    sys.exit(main())
