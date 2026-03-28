#!/usr/bin/env python3
"""Run all Block1 EDA entry-point scripts (preprocess, schema, visuals)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

# Executable scripts in order (eda_block1_common.py is import-only).
STEPS = [
    "eda_block1_preprocess.py",
    "eda_block1_schema.py",
    "eda_block1_visuals.py",
]


def python_for_project() -> Path:
    if sys.platform == "win32":
        candidate = ROOT / "venv" / "Scripts" / "python.exe"
    else:
        candidate = ROOT / "venv" / "bin" / "python"
    if candidate.is_file():
        return candidate
    return Path(sys.executable)


def main() -> int:
    if not SCRIPTS.is_dir():
        print(f"Missing scripts directory: {SCRIPTS}", file=sys.stderr)
        return 1

    py = python_for_project()
    for name in STEPS:
        path = SCRIPTS / name
        if not path.is_file():
            print(f"Missing {path}", file=sys.stderr)
            return 1
        cmd = [str(py), name]
        print("+", " ".join(cmd), f"(cwd={SCRIPTS})", flush=True)
        subprocess.run(cmd, cwd=SCRIPTS, check=True)
    print("All scripts finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
