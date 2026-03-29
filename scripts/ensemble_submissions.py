#!/usr/bin/env python3
"""Average two block2/block3 submission CSVs (semicolon-separated)."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mean-ensemble two submission CSVs (same quote_id order).")
    p.add_argument("csv_a", type=Path, help="First submission CSV (; sep)")
    p.add_argument("csv_b", type=Path, help="Second submission CSV (; sep)")
    p.add_argument("-o", "--output", type=Path, required=True, help="Output CSV path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    s1 = pd.read_csv(args.csv_a, sep=";")
    s2 = pd.read_csv(args.csv_b, sep=";")
    if not s1["quote_id"].equals(s2["quote_id"]):
        raise ValueError("quote_id columns differ; align rows before ensembling.")
    price_cols = [c for c in s1.columns if c != "quote_id"]
    out = s1.copy()
    out[price_cols] = (s1[price_cols].astype("float64") + s2[price_cols].astype("float64")) / 2.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep=";", index=False)
    print(f"Wrote {args.output} ({len(out)} rows)")


if __name__ == "__main__":
    main()
