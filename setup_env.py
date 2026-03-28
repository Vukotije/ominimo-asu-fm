#!/usr/bin/env python3
"""Create ./venv (if missing) and install packages from requirements.txt."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / "venv"
REQUIREMENTS = ROOT / "requirements.txt"


def venv_python() -> Path:
    if sys.platform == "win32":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    if not REQUIREMENTS.is_file():
        print(f"Missing {REQUIREMENTS}", file=sys.stderr)
        return 1

    if not VENV_DIR.is_dir():
        run([sys.executable, "-m", "venv", str(VENV_DIR)])
    else:
        print(f"Using existing venv: {VENV_DIR}")

    py = venv_python()
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(py), "-m", "pip", "install", "-r", str(REQUIREMENTS)])

    print()
    print("Setup finished.")
    if sys.platform == "win32":
        print(r'  Activate:  .\venv\Scripts\Activate.ps1')
    else:
        print("  Activate:  source venv/bin/activate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
