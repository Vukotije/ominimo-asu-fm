#!/usr/bin/env python3

"""Generate figures summarizing Block 1 correlation + combination findings."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_block1_common import FIGURES_DIR, TABLES_DIR, ensure_output_dirs, price_columns
from eda_block1_preprocess import preprocess_block1

REPORT_PATH = TABLES_DIR.parent / "block1_feature_combinations_figures.md"


def _pair_name(row: pd.Series) -> str:
    return f"{row['feature_a']} + {row['feature_b']}"


def plot_single_feature_eta(single_impact: pd.DataFrame) -> None:
    top = single_impact.sort_values("eta_squared", ascending=True).tail(10).copy()
    plt.figure(figsize=(10, 6))
    plt.barh(top["feature"], top["eta_squared"], color="#4C78A8")
    plt.title("Top Single Features by Impact on Median Price (eta^2)")
    plt.xlabel("eta^2 (variance explained)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block1_combo_single_feature_eta2.png", dpi=220)
    plt.close()


def plot_non_payment_synergy(pair_impact: pd.DataFrame) -> None:
    subset = pair_impact[
        (pair_impact["feature_a"] != "payment_frequency") & (pair_impact["feature_b"] != "payment_frequency")
    ].copy()
    subset = subset.sort_values("synergy_over_best_single", ascending=False).head(12)
    subset["pair"] = subset.apply(_pair_name, axis=1)

    plt.figure(figsize=(12, 7))
    plt.barh(subset["pair"], subset["synergy_over_best_single"], color="#F28E2B")
    plt.title("Top Interaction Synergy (excluding payment_frequency)")
    plt.xlabel("Synergy over best single feature (eta^2)")
    plt.ylabel("Feature combination")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block1_combo_top_non_payment_synergy.png", dpi=220)
    plt.close()


def plot_pair_eta_heatmap(pair_impact: pd.DataFrame, single_impact: pd.DataFrame) -> None:
    key_features = single_impact["feature"].head(8).tolist()
    rows = []
    for _, row in pair_impact.iterrows():
        a = row["feature_a"]
        b = row["feature_b"]
        if a not in key_features or b not in key_features:
            continue
        rows.append((a, b, row["eta_squared_pair"]))
        rows.append((b, a, row["eta_squared_pair"]))
    for feature in key_features:
        self_eta = single_impact.loc[single_impact["feature"] == feature, "eta_squared"].iloc[0]
        rows.append((feature, feature, self_eta))

    matrix = pd.DataFrame(rows, columns=["x", "y", "value"]).pivot(index="y", columns="x", values="value")
    matrix = matrix.reindex(index=key_features, columns=key_features)

    plt.figure(figsize=(10, 8))
    im = plt.imshow(matrix.values, cmap="YlOrRd", aspect="auto")
    cbar = plt.colorbar(im)
    cbar.set_label("eta^2 impact")
    plt.xticks(range(len(key_features)), key_features, rotation=45, ha="right")
    plt.yticks(range(len(key_features)), key_features)
    for i in range(len(key_features)):
        for j in range(len(key_features)):
            value = matrix.iloc[i, j]
            if pd.notna(value):
                plt.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8, color="#111111")
    plt.title("Pair Impact Heatmap (eta^2) for Key Features")
    plt.xlabel("Feature")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block1_combo_pair_eta2_heatmap.png", dpi=220)
    plt.close()


def plot_extreme_segment_lifts(top_segments: pd.DataFrame) -> None:
    preferred_pairs = {
        "claim_free_years_bin + vehicle_value_new_bin",
        "contractor_age_bin + vehicle_value_new_bin",
        "coverage + claim_free_years_bin",
    }
    df = top_segments.copy()
    df["pair"] = df.apply(_pair_name, axis=1)
    df = df[df["pair"].isin(preferred_pairs)].copy()
    if df.empty:
        return

    df["segment"] = df["pair"] + " :: " + df["feature_a_value"].astype(str) + " | " + df["feature_b_value"].astype(str)
    top_pos = df.sort_values("lift_pct_vs_overall", ascending=False).head(8)
    top_neg = df.sort_values("lift_pct_vs_overall", ascending=True).head(8)
    plot_df = pd.concat([top_pos, top_neg], ignore_index=True).drop_duplicates(subset=["segment"])
    plot_df = plot_df.sort_values("lift_pct_vs_overall", ascending=True)

    colors = np.where(plot_df["lift_pct_vs_overall"] >= 0, "#59A14F", "#E15759")
    plt.figure(figsize=(13, 8))
    plt.barh(plot_df["segment"], plot_df["lift_pct_vs_overall"], color=colors)
    plt.axvline(0, color="#333333", linewidth=1)
    plt.title("Most Extreme Segment Lifts for Top Risk Combinations")
    plt.xlabel("Lift vs pair baseline (%)")
    plt.ylabel("Feature-value combination")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block1_combo_extreme_segment_lifts.png", dpi=220)
    plt.close()


def plot_claimfree_value_heatmap(frame: pd.DataFrame) -> None:
    pair = frame[["claim_free_years_bin", "vehicle_value_new_bin", "median_quoted_price"]].dropna().copy()
    if pair.empty:
        return
    agg = (
        pair.groupby(["claim_free_years_bin", "vehicle_value_new_bin"], observed=False)["median_quoted_price"]
        .median()
        .reset_index()
    )
    table = agg.pivot(index="claim_free_years_bin", columns="vehicle_value_new_bin", values="median_quoted_price")
    table = table.sort_index()

    plt.figure(figsize=(8, 6))
    im = plt.imshow(table.values, cmap="viridis", aspect="auto")
    cbar = plt.colorbar(im)
    cbar.set_label("Median quoted price")
    plt.xticks(range(len(table.columns)), table.columns, rotation=0)
    plt.yticks(range(len(table.index)), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            if pd.notna(value):
                plt.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8, color="white")
    plt.title("Median Price: Claim-Free Years Bin x Vehicle Value Bin")
    plt.xlabel("Vehicle value quantile bin")
    plt.ylabel("Claim-free years bin")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block1_combo_claimfree_x_value_heatmap.png", dpi=220)
    plt.close()


def write_figures_report() -> None:
    lines = [
        "# Block 1 — Combination Analysis Figures",
        "",
        "These figures summarize the most important effects discovered in the feature correlation and interaction analysis.",
        "",
        "## Figures",
        "",
        "- `reports/figures/block1_combo_single_feature_eta2.png`",
        "- `reports/figures/block1_combo_top_non_payment_synergy.png`",
        "- `reports/figures/block1_combo_pair_eta2_heatmap.png`",
        "- `reports/figures/block1_combo_extreme_segment_lifts.png`",
        "- `reports/figures/block1_combo_claimfree_x_value_heatmap.png`",
        "",
        "## Reading guide",
        "",
        "- Single-feature eta^2 chart shows individual variable strength against median quoted price.",
        "- Non-payment synergy chart highlights combinations that add substantial explanatory power beyond single features.",
        "- Pair heatmap compares joint impacts across key features.",
        "- Extreme segment lifts chart shows concrete high-price and low-price combination segments.",
        "- Claim-free x value heatmap gives an intuitive interaction view for a top risk pair.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()

    single_impact = pd.read_csv(TABLES_DIR / "block1_combo_single_feature_impact.csv")
    pair_impact = pd.read_csv(TABLES_DIR / "block1_combo_pair_impact.csv")
    top_segments = pd.read_csv(TABLES_DIR / "block1_combo_top_segments.csv")

    frame, _ = preprocess_block1()
    prices = price_columns(frame.columns)
    frame["median_quoted_price"] = frame[prices].median(axis=1, skipna=True)
    frame = frame[frame["median_quoted_price"].notna()].copy()

    plot_single_feature_eta(single_impact)
    plot_non_payment_synergy(pair_impact)
    plot_pair_eta_heatmap(pair_impact, single_impact)
    plot_extreme_segment_lifts(top_segments)
    plot_claimfree_value_heatmap(frame)
    write_figures_report()

    print(f"Wrote combination figures under {FIGURES_DIR}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
