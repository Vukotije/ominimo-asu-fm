#!/usr/bin/env python3
"""Analyze OOF residuals by insurer and segment to identify bias hotspots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, add_segment_bins, ensure_output_dirs
    from train_baseline_utils import load_locked_block
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, add_segment_bins, ensure_output_dirs
    from scripts.train_baseline_utils import load_locked_block


BASE_SEGMENT_COLUMNS = [
    "coverage",
    "claim_free_years",
    "contractor_age",
    "vehicle_value_new",
    "vehicle_planned_annual_mileage",
    "postal_code_urban_category",
]
BIN_SEGMENT_COLUMNS = [
    "claim_free_years_bin",
    "contractor_age_bin",
    "vehicle_value_new_bin",
    "vehicle_planned_annual_mileage_bin",
]
SEGMENT_COLUMNS = [
    "coverage",
    "claim_free_years_bin",
    "contractor_age_bin",
    "vehicle_value_new_bin",
    "vehicle_planned_annual_mileage_bin",
    "postal_code_urban_category",
]
WORST_ROW_LIMIT = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze grouped-CV residuals for a baseline run.")
    parser.add_argument(
        "--oof-path",
        default=str(TABLES_DIR / "catboost_20min_probe_oof_predictions.csv"),
        help="Path to OOF predictions CSV.",
    )
    parser.add_argument(
        "--summary-path",
        default=str(TABLES_DIR / "catboost_20min_probe_summary.csv"),
        help="Path to baseline summary CSV for consistency checks.",
    )
    parser.add_argument(
        "--output-prefix",
        default="catboost_20min_probe_residuals",
        help="Prefix for residual analysis outputs.",
    )
    return parser.parse_args()


def load_segment_frame() -> tuple[pd.DataFrame, dict]:
    frame, metadata, _, policy_path = load_locked_block("block1")
    frame = frame.copy()
    add_segment_bins(frame)
    segment_frame = frame[["quote_id", *BASE_SEGMENT_COLUMNS, *BIN_SEGMENT_COLUMNS]].copy()
    extra_metadata = {
        "policy_path": str(policy_path),
        "reference_date": metadata["reference_date"],
        "row_count": metadata["row_count"],
    }
    return segment_frame, extra_metadata


def build_residual_long(oof: pd.DataFrame, segment_frame: pd.DataFrame) -> pd.DataFrame:
    residuals = oof.copy()
    residuals["residual"] = residuals["y_true"] - residuals["y_pred"]
    joined = residuals.merge(segment_frame, on="quote_id", how="left", validate="many_to_one")
    return joined


def summarize_by_insurer(residuals: pd.DataFrame) -> pd.DataFrame:
    fold_mae = (
        residuals.groupby(["insurer", "fold_id"])
        .agg(fold_mae=("abs_error", "mean"))
        .reset_index()
    )
    fold_mae_summary = fold_mae.groupby("insurer").agg(mae=("fold_mae", "mean")).reset_index()
    summary = (
        residuals.groupby("insurer")
        .agg(
            n_scored_rows=("quote_id", "size"),
            pooled_mae=("abs_error", "mean"),
            mean_residual=("residual", "mean"),
            median_residual=("residual", "median"),
            residual_std=("residual", "std"),
            p90_abs_error=("abs_error", lambda values: values.quantile(0.90)),
            p95_abs_error=("abs_error", lambda values: values.quantile(0.95)),
        )
        .reset_index()
        .merge(fold_mae_summary, on="insurer", how="left")
        .sort_values("mae", ascending=False)
    )
    summary = summary[
        [
            "insurer",
            "n_scored_rows",
            "mae",
            "pooled_mae",
            "mean_residual",
            "median_residual",
            "residual_std",
            "p90_abs_error",
            "p95_abs_error",
        ]
    ]
    return summary


def summarize_by_segment(residuals: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for segment_column in SEGMENT_COLUMNS:
        grouped = (
            residuals.groupby(["insurer", segment_column], dropna=False, observed=False)
            .agg(
                n_rows=("quote_id", "size"),
                mae=("abs_error", "mean"),
                mean_residual=("residual", "mean"),
                median_residual=("residual", "median"),
                p90_abs_error=("abs_error", lambda values: values.quantile(0.90)),
            )
            .reset_index()
            .rename(columns={segment_column: "segment_value"})
        )
        grouped["segment_column"] = segment_column
        rows.append(grouped[["segment_column", "segment_value", "insurer", "n_rows", "mae", "mean_residual", "median_residual", "p90_abs_error"]])
    return pd.concat(rows, ignore_index=True)


def build_worst_rows(residuals: pd.DataFrame) -> pd.DataFrame:
    return residuals.sort_values("abs_error", ascending=False).head(WORST_ROW_LIMIT)[
        [
            "quote_id",
            "insurer",
            "fold_id",
            "y_true",
            "y_pred",
            "residual",
            "abs_error",
            *SEGMENT_COLUMNS,
        ]
    ].reset_index(drop=True)


def build_verification(
    residuals: pd.DataFrame,
    oof: pd.DataFrame,
    insurer_summary: pd.DataFrame,
    baseline_summary: pd.DataFrame,
) -> dict:
    baseline_lookup = baseline_summary.set_index("insurer")
    mae_deltas = {}
    for row in insurer_summary.itertuples(index=False):
        baseline_mae = float(baseline_lookup.loc[row.insurer, "mean_mae"])
        mae_deltas[row.insurer] = float(abs(row.mae - baseline_mae))

    required_segment_columns_present = {
        column: bool(column in residuals.columns) for column in [*BASE_SEGMENT_COLUMNS, *BIN_SEGMENT_COLUMNS]
    }
    segment_null_counts = {column: int(residuals[column].isna().sum()) for column in [*BASE_SEGMENT_COLUMNS, *BIN_SEGMENT_COLUMNS]}

    return {
        "oof_row_count": int(len(oof)),
        "residual_row_count": int(len(residuals)),
        "row_count_matches_oof": int(len(oof)) == int(len(residuals)),
        "missing_quote_id_rows": int(residuals["quote_id"].isna().sum()),
        "missing_insurer_rows": int(residuals["insurer"].isna().sum()),
        "required_segment_columns_present": required_segment_columns_present,
        "segment_null_counts": segment_null_counts,
        "insurer_mae_abs_deltas_vs_baseline_summary": mae_deltas,
        "insurer_mae_matches_baseline_summary": all(delta < 1e-9 for delta in mae_deltas.values()),
    }


def write_markdown_report(
    insurer_summary: pd.DataFrame,
    segment_summary: pd.DataFrame,
    worst_rows: pd.DataFrame,
    verification: dict,
    output_path: Path,
) -> None:
    hardest = insurer_summary.sort_values("mae", ascending=False).head(4)
    strongest_under = insurer_summary.sort_values("mean_residual", ascending=False).head(3)
    strongest_over = insurer_summary[insurer_summary["mean_residual"] < 0].sort_values("mean_residual", ascending=True).head(3)
    highest_mae_segments = segment_summary.sort_values(["mae", "n_rows"], ascending=[False, False]).head(8)
    strongest_positive_bias_segments = segment_summary.sort_values("mean_residual", ascending=False).head(5)
    strongest_negative_bias_segments = segment_summary.sort_values("mean_residual", ascending=True).head(5)
    hotspot_insurers = {"E", "I", "H", "K"}
    present_hotspots = [insurer for insurer in hardest["insurer"].tolist() if insurer in hotspot_insurers]

    lines = [
        "# Residual Analysis",
        "",
        "## Hardest Insurers",
        "",
    ]
    for row in hardest.itertuples(index=False):
        lines.append(
            f"- Insurer `{row.insurer}`: MAE `{row.mae:.6f}`, pooled MAE `{row.pooled_mae:.6f}`, "
            f"mean residual `{row.mean_residual:.6f}`, p95 abs error `{row.p95_abs_error:.6f}`"
        )
    lines.extend(["", "## Signed Bias", ""])
    for row in strongest_under.itertuples(index=False):
        lines.append(f"- Strongest underprediction: insurer `{row.insurer}` with mean residual `{row.mean_residual:.6f}`")
    if strongest_over.empty:
        lines.append("- No insurer shows net overprediction at the overall mean-residual level.")
    else:
        for row in strongest_over.itertuples(index=False):
            lines.append(f"- Strongest overprediction: insurer `{row.insurer}` with mean residual `{row.mean_residual:.6f}`")

    lines.extend(["", "## Hardest Segments", ""])
    for row in highest_mae_segments.itertuples(index=False):
        lines.append(
            f"- `{row.segment_column}={row.segment_value}` for insurer `{row.insurer}`: MAE `{row.mae:.6f}` over `{row.n_rows}` rows"
        )

    lines.extend(["", "## Bias Hotspots", ""])
    for row in strongest_positive_bias_segments.itertuples(index=False):
        lines.append(
            f"- Underprediction hotspot: `{row.segment_column}={row.segment_value}` for insurer `{row.insurer}` with mean residual `{row.mean_residual:.6f}`"
        )
    for row in strongest_negative_bias_segments.itertuples(index=False):
        lines.append(
            f"- Overprediction hotspot: `{row.segment_column}={row.segment_value}` for insurer `{row.insurer}` with mean residual `{row.mean_residual:.6f}`"
        )

    lines.extend(
        [
            "",
            "## Current Hotspot Check",
            "",
            f"- Prior hard insurers still near the top: `{', '.join(present_hotspots) if present_hotspots else 'none of E/I/H/K in top-4 MAE'}`",
            "",
            "## Recommendations",
            "",
            "- Add nonlinear claim-history features if claim-free-year bins dominate the worst residual slices.",
            "- Improve expensive-vehicle handling if vehicle-value bins dominate the largest errors.",
            "- Consider insurer-specific treatment for the hardest insurers if they remain persistent outliers.",
            "- Revisit coverage and urbanity interactions if those segments show consistent signed bias.",
            "",
            "## Worst Rows",
            "",
            f"- Stored top `{len(worst_rows)}` largest-error rows for qualitative inspection.",
            "",
            "## Verification",
            "",
            f"- Residual row count matches OOF: `{verification['row_count_matches_oof']}`",
            f"- Insurer MAE matches baseline summary: `{verification['insurer_mae_matches_baseline_summary']}`",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_output_dirs()

    oof_path = Path(args.oof_path)
    summary_path = Path(args.summary_path)

    oof = pd.read_csv(oof_path)
    baseline_summary = pd.read_csv(summary_path)
    baseline_summary = baseline_summary[baseline_summary["insurer"] != "OVERALL"].copy()

    segment_frame, metadata = load_segment_frame()
    residuals = build_residual_long(oof, segment_frame)
    insurer_summary = summarize_by_insurer(residuals)
    segment_summary = summarize_by_segment(residuals)
    worst_rows = build_worst_rows(residuals)
    verification = build_verification(residuals, oof, insurer_summary, baseline_summary)
    verification["source_oof_path"] = str(oof_path)
    verification["source_summary_path"] = str(summary_path)
    verification["policy_path"] = metadata["policy_path"]
    verification["reference_date"] = metadata["reference_date"]

    long_path = TABLES_DIR / f"{args.output_prefix}_long.csv"
    insurer_summary_path = TABLES_DIR / f"{args.output_prefix}_insurer_summary.csv"
    segment_summary_path = TABLES_DIR / f"{args.output_prefix}_segment_summary.csv"
    worst_rows_path = TABLES_DIR / f"{args.output_prefix}_worst_rows.csv"
    verification_path = TABLES_DIR / f"{args.output_prefix}_verification.json"
    report_path = REPORTS_DIR / f"{args.output_prefix}.md"

    residuals.to_csv(long_path, index=False)
    insurer_summary.to_csv(insurer_summary_path, index=False)
    segment_summary.to_csv(segment_summary_path, index=False)
    worst_rows.to_csv(worst_rows_path, index=False)
    verification_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    write_markdown_report(insurer_summary, segment_summary, worst_rows, verification, report_path)

    print(f"Wrote {long_path}")
    print(f"Wrote {insurer_summary_path}")
    print(f"Wrote {segment_summary_path}")
    print(f"Wrote {worst_rows_path}")
    print(f"Wrote {verification_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
