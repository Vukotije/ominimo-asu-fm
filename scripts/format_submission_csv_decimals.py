#!/usr/bin/env python3
"""Round insurer price columns to 2 decimal places in a submission CSV (; sep)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Format submission CSV prices to 2 decimal places.")
    p.add_argument("input_csv", type=Path, help="Input path (semicolon-separated)")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output path (default: overwrite input)")
    p.add_argument("--sep", default=";", help="CSV separator (default ;)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output or args.input_csv
    df = pd.read_csv(args.input_csv, sep=args.sep)
    if "quote_id" not in df.columns:
        raise ValueError("Expected a quote_id column")
    price_cols = [c for c in df.columns if c != "quote_id"]
    for c in price_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").round(2)
    # float_format affects float columns only; quote_id stays integer-like if integral
    df.to_csv(out, sep=args.sep, index=False, float_format="%.2f")
    print(f"Wrote {out} ({len(df)} rows, {len(price_cols)} price columns @ 2 decimals)")


if __name__ == "__main__":
    main()
