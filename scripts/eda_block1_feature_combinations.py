#!/usr/bin/env python3

"""Find impactful feature combinations for Block 1 insurance price."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from eda_block1_common import TABLES_DIR, ensure_output_dirs, price_columns
from eda_block1_preprocess import preprocess_block1

REPORT_PATH = TABLES_DIR.parent / "block1_feature_combinations.md"

FEATURES_FOR_COMBINATIONS = [
    "payment_frequency",
    "coverage",
    "claim_free_years_bin",
    "contractor_age_bin",
    "vehicle_age_bin",
    "vehicle_value_new_bin",
    "vehicle_planned_annual_mileage_bin",
    "vehicle_fuel_type",
    "postal_code_urban_category",
    "province",
]

MIN_PAIRWISE_ROWS = 50_000
MIN_SEGMENT_SIZE = 2_000
TOP_PAIR_COUNT = 25
TOP_SEGMENT_COUNT = 5


def _eta_squared(category: pd.Series, numeric: pd.Series) -> tuple[float, int]:
    """Correlation ratio eta^2 for categorical vs numeric (0..1)."""
    mask = category.notna() & numeric.notna()
    c = category[mask].astype("string")
    y = numeric[mask].astype(float)
    if len(y) < 2 or c.nunique() < 2:
        return float("nan"), int(mask.sum())

    overall_mean = y.mean()
    ss_total = ((y - overall_mean) ** 2).sum()
    if ss_total == 0:
        return float("nan"), int(len(y))

    ss_between = 0.0
    for _, group in y.groupby(c):
        ss_between += len(group) * (group.mean() - overall_mean) ** 2
    return float(ss_between / ss_total), int(len(y))


def _single_feature_impact(frame: pd.DataFrame, target: str, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        eta2, n = _eta_squared(frame[feature], frame[target])
        rows.append(
            {
                "feature": feature,
                "eta_squared": eta2 if np.isfinite(eta2) else np.nan,
                "n_non_null": n,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("eta_squared", ascending=False, na_position="last").reset_index(drop=True)


def _pair_feature_impact(
    frame: pd.DataFrame,
    target: str,
    features: list[str],
    single_impact: pd.DataFrame,
) -> pd.DataFrame:
    single_lookup = single_impact.set_index("feature")["eta_squared"].to_dict()
    rows = []
    for feature_a, feature_b in itertools.combinations(features, 2):
        subset = frame[[feature_a, feature_b, target]].dropna()
        n_non_null = int(len(subset))
        if n_non_null < MIN_PAIRWISE_ROWS:
            continue

        combined = (
            subset[feature_a].astype("string").fillna("<NA>")
            + " | "
            + subset[feature_b].astype("string").fillna("<NA>")
        )
        eta2_pair, _ = _eta_squared(combined, subset[target])

        eta_a = single_lookup.get(feature_a, np.nan)
        eta_b = single_lookup.get(feature_b, np.nan)
        best_single = np.nanmax([eta_a, eta_b])
        additive_expected = eta_a + eta_b - (eta_a * eta_b) if pd.notna(eta_a) and pd.notna(eta_b) else np.nan

        rows.append(
            {
                "feature_a": feature_a,
                "feature_b": feature_b,
                "eta_squared_pair": eta2_pair if np.isfinite(eta2_pair) else np.nan,
                "eta_squared_a": eta_a,
                "eta_squared_b": eta_b,
                "best_single_eta_squared": best_single,
                "synergy_over_best_single": (
                    eta2_pair - best_single if pd.notna(best_single) and np.isfinite(eta2_pair) else np.nan
                ),
                "uplift_over_additive_expectation": (
                    eta2_pair - additive_expected
                    if pd.notna(additive_expected) and np.isfinite(eta2_pair)
                    else np.nan
                ),
                "n_non_null": n_non_null,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("eta_squared_pair", ascending=False, na_position="last").reset_index(drop=True)


def _top_segments_for_pair(
    frame: pd.DataFrame,
    target: str,
    feature_a: str,
    feature_b: str,
) -> pd.DataFrame:
    subset = frame[[feature_a, feature_b, target]].dropna()
    if subset.empty:
        return pd.DataFrame()

    overall_mean = float(subset[target].mean())
    grouped = (
        subset.groupby([feature_a, feature_b], observed=True)[target]
        .agg(["count", "mean", "median"])
        .reset_index()
        .rename(columns={"count": "n_rows", "mean": "avg_price", "median": "median_price"})
    )
    grouped = grouped[grouped["n_rows"] >= MIN_SEGMENT_SIZE].copy()
    if grouped.empty:
        return pd.DataFrame()

    grouped["delta_vs_overall"] = grouped["avg_price"] - overall_mean
    grouped["lift_pct_vs_overall"] = np.where(
        overall_mean > 0,
        (grouped["avg_price"] / overall_mean - 1.0) * 100.0,
        np.nan,
    )
    grouped["feature_a"] = feature_a
    grouped["feature_b"] = feature_b
    grouped["overall_avg_price_for_pair_population"] = overall_mean

    top_high = grouped.sort_values("delta_vs_overall", ascending=False).head(TOP_SEGMENT_COUNT)
    top_low = grouped.sort_values("delta_vs_overall", ascending=True).head(TOP_SEGMENT_COUNT)
    out = pd.concat([top_high, top_low], ignore_index=True)
    out = out.drop_duplicates(subset=[feature_a, feature_b], keep="first")
    return out[
        [
            "feature_a",
            "feature_b",
            feature_a,
            feature_b,
            "n_rows",
            "avg_price",
            "median_price",
            "overall_avg_price_for_pair_population",
            "delta_vs_overall",
            "lift_pct_vs_overall",
        ]
    ].rename(columns={feature_a: "feature_a_value", feature_b: "feature_b_value"})


def _pair_line(row: pd.Series) -> str:
    return (
        f"| `{row['feature_a']}` + `{row['feature_b']}`"
        f" | {row['eta_squared_pair']:.4f}"
        f" | {row['best_single_eta_squared']:.4f}"
        f" | {row['synergy_over_best_single']:.4f}"
        f" | {int(row['n_non_null']):,} |"
    )


def _segment_line(row: pd.Series) -> str:
    return (
        f"| `{row['feature_a']}` + `{row['feature_b']}`"
        f" | `{row['feature_a_value']}`"
        f" | `{row['feature_b_value']}`"
        f" | {int(row['n_rows']):,}"
        f" | {row['avg_price']:.2f}"
        f" | {row['delta_vs_overall']:+.2f}"
        f" | {row['lift_pct_vs_overall']:+.1f}% |"
    )


def write_report(
    frame: pd.DataFrame,
    single_impact: pd.DataFrame,
    pair_impact: pd.DataFrame,
    top_segments: pd.DataFrame,
) -> None:
    overall_avg = float(frame["median_quoted_price"].mean())
    top_pairs = pair_impact.head(TOP_PAIR_COUNT)
    top_synergy = pair_impact.sort_values("synergy_over_best_single", ascending=False).head(TOP_PAIR_COUNT)
    non_payment = pair_impact[
        (pair_impact["feature_a"] != "payment_frequency") & (pair_impact["feature_b"] != "payment_frequency")
    ].copy()
    top_non_payment = non_payment.head(15)

    lines = [
        "# Block 1 — Most impactful feature combinations for price",
        "",
        "Method:",
        "",
        "- Target is `median_quoted_price` per quote (median of available `Insurer_*_price` values).",
        "- Single-feature impact uses eta-squared (`eta²`) versus target.",
        "- Pair impact uses eta-squared of the joint bucket `feature_a | feature_b` versus target.",
        "- `synergy_over_best_single` = `eta²(pair) - max(eta²(feature_a), eta²(feature_b))`.",
        f"- Minimum rows for pair evaluation: `{MIN_PAIRWISE_ROWS:,}`; minimum rows for segment details: `{MIN_SEGMENT_SIZE:,}`.",
        f"- Overall average median quoted price: `{overall_avg:.2f}`.",
        "",
        "## Strongest single features (eta²)",
        "",
        "| Feature | eta² | n |",
        "| --- | ---: | ---: |",
    ]

    for _, row in single_impact.iterrows():
        eta = row["eta_squared"]
        eta_s = f"{eta:.4f}" if pd.notna(eta) else ""
        lines.append(f"| `{row['feature']}` | {eta_s} | {int(row['n_non_null']):,} |")

    lines.extend(
        [
            "",
            f"## Top {TOP_PAIR_COUNT} combinations by absolute pair impact (eta²)",
            "",
            "| Combination | pair eta² | best single eta² | synergy over best single | n |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in top_pairs.iterrows():
        lines.append(_pair_line(row))

    lines.extend(
        [
            "",
            f"## Top {TOP_PAIR_COUNT} combinations by synergy over best single",
            "",
            "| Combination | pair eta² | best single eta² | synergy over best single | n |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in top_synergy.iterrows():
        lines.append(_pair_line(row))

    lines.extend(
        [
            "",
            "## Top combinations excluding `payment_frequency`",
            "",
            "| Combination | pair eta² | best single eta² | synergy over best single | n |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in top_non_payment.iterrows():
        lines.append(_pair_line(row))

    lines.extend(
        [
            "",
            "## Most extreme high/low price segments within top-synergy pairs",
            "",
            "| Combination | Feature A value | Feature B value | n | avg price | delta vs pair overall | lift |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in top_segments.iterrows():
        lines.append(_segment_line(row))

    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `reports/tables/block1_combo_single_feature_impact.csv`",
            "- `reports/tables/block1_combo_pair_impact.csv`",
            "- `reports/tables/block1_combo_top_segments.csv`",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    frame, _ = preprocess_block1()

    prices = price_columns(frame.columns)
    frame = frame.copy()
    frame["median_quoted_price"] = frame[prices].median(axis=1, skipna=True)
    frame = frame[frame["median_quoted_price"].notna()].copy()

    features = [column for column in FEATURES_FOR_COMBINATIONS if column in frame.columns]
    single_impact = _single_feature_impact(frame, "median_quoted_price", features)
    pair_impact = _pair_feature_impact(frame, "median_quoted_price", features, single_impact)

    top_synergy_pairs = pair_impact.sort_values("synergy_over_best_single", ascending=False).head(10)
    segment_rows = []
    for _, row in top_synergy_pairs.iterrows():
        segment_rows.append(
            _top_segments_for_pair(
                frame,
                "median_quoted_price",
                row["feature_a"],
                row["feature_b"],
            )
        )
    top_segments = pd.concat(segment_rows, ignore_index=True) if segment_rows else pd.DataFrame()

    single_impact.to_csv(TABLES_DIR / "block1_combo_single_feature_impact.csv", index=False)
    pair_impact.to_csv(TABLES_DIR / "block1_combo_pair_impact.csv", index=False)
    top_segments.to_csv(TABLES_DIR / "block1_combo_top_segments.csv", index=False)

    run_meta = {
        "evaluated_features": features,
        "single_feature_count": int(len(single_impact)),
        "pair_count": int(len(pair_impact)),
        "rows_used": int(len(frame)),
        "min_pairwise_rows": MIN_PAIRWISE_ROWS,
        "min_segment_size": MIN_SEGMENT_SIZE,
    }
    (TABLES_DIR / "block1_combo_run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    write_report(frame, single_impact, pair_impact, top_segments)

    print(f"Wrote combination tables under {TABLES_DIR}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
