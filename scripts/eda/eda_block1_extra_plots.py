#!/usr/bin/env python3
"""
Extra EDA plots: vehicle age, annual mileage, and power-to-weight ratio.
Run from the project root:  python scripts/eda_block1_extra_plots.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eda_block1_common import FIGURES_DIR, ensure_output_dirs, price_columns
from eda_block1_preprocess import preprocess_block1


def insurer_letter(column_name: str) -> str:
    return column_name.split("_")[1]


def build_segment_medians(frame: pd.DataFrame, segment_col: str) -> pd.DataFrame:
    rows = []
    for price_col in price_columns(frame.columns):
        insurer = insurer_letter(price_col)
        subset = frame[[segment_col, price_col]].dropna(subset=[segment_col, price_col])
        if subset.empty:
            continue
        for segment_value, values in subset.groupby(segment_col, observed=False)[price_col]:
            rows.append(
                {
                    "segment_value": str(segment_value),
                    "insurer": insurer,
                    "median_price": round(float(values.median()), 4),
                }
            )
    return pd.DataFrame(rows)


def plot_segment_medians(
    summary: pd.DataFrame,
    segment_col: str,
    filename: str,
    title: str,
    xlabel: str,
) -> None:
    if summary.empty:
        print(f"  Skipping {filename} — no data.")
        return
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=summary, x="segment_value", y="median_price", hue="insurer", marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Median price")
    plt.legend(title="Insurer", ncol=4)
    plt.tight_layout()
    path = FIGURES_DIR / filename
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"  Saved {path}")


def add_power_to_weight_bin(frame: pd.DataFrame) -> pd.DataFrame:
    col = "vehicle_power_to_net_weight_ratio"
    if col not in frame.columns:
        print(f"  Column '{col}' not found — skipping power-to-weight plot.")
        return frame
    frame["power_to_weight_bin"] = pd.cut(
        frame[col],
        bins=[-np.inf, 0.04, 0.06, 0.08, 0.10, np.inf],
        labels=["≤0.04", "0.04–0.06", "0.06–0.08", "0.08–0.10", ">0.10"],
    )
    return frame


def main() -> None:
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")

    print("Loading and preprocessing data…")
    frame, _ = preprocess_block1()
    frame = add_power_to_weight_bin(frame)

    plots = [
        (
            "vehicle_age_bin",
            "price_by_vehicle_age_bin.png",
            "Median Price by Vehicle Age",
            "Vehicle age (years)",
        ),
        (
            "vehicle_planned_annual_mileage_bin",
            "price_by_mileage_bin.png",
            "Median Price by Annual Mileage",
            "Planned annual mileage (km)",
        ),
        (
            "power_to_weight_bin",
            "price_by_power_to_weight_bin.png",
            "Median Price by Power-to-Weight Ratio",
            "Power-to-weight ratio (kW/kg)",
        ),
    ]

    for segment_col, filename, title, xlabel in plots:
        if segment_col not in frame.columns:
            print(f"  Column '{segment_col}' missing — skipping.")
            continue
        print(f"Building summary for {segment_col}…")
        summary = build_segment_medians(frame, segment_col)
        plot_segment_medians(summary, segment_col, filename, title, xlabel)

    print("Done.")


if __name__ == "__main__":
    main()
