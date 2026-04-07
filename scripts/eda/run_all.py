#!/usr/bin/env python3
"""Run all Block1 EDA entry-point scripts (preprocess, schema, visuals)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EDA_DIR = Path(__file__).resolve().parent

STEPS = [
    "eda_block1_preprocess.py",
    "eda_block1_schema.py",
    "eda_block1_visuals.py",
]


def python_for_project() -> Path:
    root = EDA_DIR.parent.parent
    if sys.platform == "win32":
        candidate = root / "venv" / "Scripts" / "python.exe"
    else:
        candidate = root / "venv" / "bin" / "python"
    if candidate.is_file():
        return candidate
    return Path(sys.executable)


def main() -> int:
    py = python_for_project()
    for name in STEPS:
        path = EDA_DIR / name
        if not path.is_file():
            print(f"Missing {path}", file=sys.stderr)
            return 1
        cmd = [str(py), name]
        print("+", " ".join(cmd), f"(cwd={EDA_DIR})", flush=True)
        subprocess.run(cmd, cwd=EDA_DIR, check=True)
    print("All scripts finished.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
