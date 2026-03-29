#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eda_block1_common import TABLES_DIR, deductible_columns, ensure_output_dirs, price_columns
from eda_block1_correlations import build_median_price_correlations
from eda_block1_preprocess import preprocess_block1
from eda_block1_schema import build_schema_summary


OUTPUT_PREFIX = "block1_requested"
RANDOM_SEED = 42
COMPACT_SAMPLE_PER_COVERAGE = 20
CORRELATION_TOP_N = 50


def output_path(name: str) -> Path:
    return TABLES_DIR / f"{OUTPUT_PREFIX}_{name}.csv"


def ordered_unique_values(series: pd.Series) -> list:
    non_null = series.dropna()
    if isinstance(series.dtype, pd.CategoricalDtype):
        categories = list(series.cat.categories)
        present = set(non_null.tolist())
        values = [value for value in categories if value in present]
    else:
        values = sorted(non_null.unique().tolist())
    if series.isna().any():
        values.append(np.nan)
    return values


def format_segment_value(value) -> str:
    if pd.isna(value):
        return "<NA>"
    return str(value)


def format_postal_code(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype("Int64")
    return numeric.astype("string").str.zfill(2)


def add_requested_segment_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    if "coverage" in frame.columns:
        frame["segment_coverage_type"] = pd.Categorical(
            frame["coverage"],
            categories=["mtpl", "limited_casco", "casco"],
            ordered=True,
        )

    if "contractor_age" in frame.columns:
        frame["segment_driver_age"] = pd.cut(
            frame["contractor_age"],
            bins=[0, 24, 34, 44, 54, 64, np.inf],
            labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            include_lowest=True,
        )

    if "claim_free_years" in frame.columns:
        frame["segment_claim_free_years"] = pd.cut(
            frame["claim_free_years"],
            bins=[-np.inf, -1, 0, 2, 5, 10, 15, np.inf],
            labels=["<0", "0", "1-2", "3-5", "6-10", "11-15", "16+"],
        )

    if "vehicle_planned_annual_mileage" in frame.columns:
        frame["segment_annual_mileage"] = pd.cut(
            frame["vehicle_planned_annual_mileage"],
            bins=[0, 10000, 15000, 20000, 25000, 30000, np.inf],
            labels=["0-10k", "10-15k", "15-20k", "20-25k", "25-30k", "30k+"],
            include_lowest=True,
        )

    if "vehicle_age" in frame.columns:
        frame["segment_vehicle_age"] = pd.cut(
            frame["vehicle_age"],
            bins=[-np.inf, 3, 7, 12, 20, np.inf],
            labels=["0-3", "4-7", "8-12", "13-20", "21+"],
        )

    if "vehicle_value_new" in frame.columns:
        frame["segment_vehicle_estimated_new_value"] = pd.cut(
            frame["vehicle_value_new"],
            bins=[0, 15000, 25000, 40000, 60000, np.inf],
            labels=["0-15k", "15-25k", "25-40k", "40-60k", "60k+"],
            include_lowest=True,
        )

    if "vehicle_fuel_type" in frame.columns:
        frame["segment_fuel_type"] = frame["vehicle_fuel_type"].astype("string")

    if "usage" in frame.columns:
        frame["segment_usage_type"] = frame["usage"].astype("string")

    if "is_driver_owner" in frame.columns:
        owner_labels = frame["is_driver_owner"].map({True: "yes", False: "no"})
        frame["segment_owner_driver_flag"] = pd.Categorical(owner_labels, categories=["yes", "no"], ordered=True)

    if "postal_code_urban_category" in frame.columns:
        urban = pd.to_numeric(frame["postal_code_urban_category"], errors="coerce").astype("Int64").astype("string")
        frame["segment_urban_category"] = urban

    if "province" in frame.columns:
        frame["segment_province"] = frame["province"].astype("string")

    if "postal_code" in frame.columns:
        postal_area = format_postal_code(frame["postal_code"])
        frame["segment_postal_area"] = postal_area
        frame["segment_region"] = "R" + postal_area.str.slice(0, 1)

    return frame


def build_column_summary(frame: pd.DataFrame) -> pd.DataFrame:
    schema = build_schema_summary(frame).rename(
        columns={
            "missing_count": "null_count",
            "missing_ratio": "null_rate",
        }
    )
    keep_columns = [
        "column",
        "column_group",
        "dtype",
        "logical_type",
        "non_null_count",
        "null_count",
        "null_rate",
        "n_unique",
        "sample_values",
    ]
    return schema[keep_columns].sort_values(["column_group", "column"]).reset_index(drop=True)


def summarize_insurer_numeric(frame: pd.DataFrame, *, value_kind: str) -> pd.DataFrame:
    if value_kind == "premium":
        columns = price_columns(frame.columns)
        suffix = "_price"
    elif value_kind == "deductible":
        columns = deductible_columns(frame.columns)
        suffix = "_deductible"
    else:
        raise ValueError(f"Unknown value kind: {value_kind}")

    rows = []
    total_rows = len(frame)
    for column in sorted(columns):
        insurer = column.removeprefix("Insurer_").removesuffix(suffix)
        series = pd.to_numeric(frame[column], errors="coerce")
        non_null = series.dropna()
        row = {
            "insurer": insurer,
            "row_count_total": total_rows,
            "non_null_count": int(non_null.shape[0]),
            "null_count": int(total_rows - non_null.shape[0]),
            "null_rate": round(float(series.isna().mean()), 6),
        }
        if non_null.empty:
            row.update(
                {
                    "mean": np.nan,
                    "median": np.nan,
                    "p10": np.nan,
                    "p25": np.nan,
                    "p75": np.nan,
                    "p90": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                }
            )
        else:
            row.update(
                {
                    "mean": round(float(non_null.mean()), 4),
                    "median": round(float(non_null.median()), 4),
                    "p10": round(float(non_null.quantile(0.10)), 4),
                    "p25": round(float(non_null.quantile(0.25)), 4),
                    "p75": round(float(non_null.quantile(0.75)), 4),
                    "p90": round(float(non_null.quantile(0.90)), 4),
                    "min": round(float(non_null.min()), 4),
                    "max": round(float(non_null.max()), 4),
                }
            )
        rows.append(row)

    return pd.DataFrame(rows).sort_values("insurer").reset_index(drop=True)


def build_quote_count_summary(frame: pd.DataFrame) -> pd.DataFrame:
    total_rows = len(frame)
    rows = []
    for price_col in sorted(price_columns(frame.columns)):
        insurer = price_col.removeprefix("Insurer_").removesuffix("_price")
        quote_count = int(frame[price_col].notna().sum())
        rows.append(
            {
                "insurer": insurer,
                "row_count_total": total_rows,
                "non_null_quote_count": quote_count,
                "null_quote_count": total_rows - quote_count,
                "quote_rate": round(quote_count / total_rows, 6),
            }
        )
    return pd.DataFrame(rows).sort_values("insurer").reset_index(drop=True)


def segment_market_stats(frame: pd.DataFrame, segment_column: str, value) -> dict[str, float | int]:
    if pd.isna(value):
        subset = frame.loc[frame[segment_column].isna(), price_columns(frame.columns)]
    else:
        subset = frame.loc[frame[segment_column] == value, price_columns(frame.columns)]
    values = subset.to_numpy(dtype="float64")
    valid = values[~np.isnan(values)]
    if valid.size == 0:
        return {
            "segment_row_count": int(len(subset)),
            "market_non_null_quote_count": 0,
            "market_mean_premium": np.nan,
            "market_median_premium": np.nan,
        }
    return {
        "segment_row_count": int(len(subset)),
        "market_non_null_quote_count": int(valid.size),
        "market_mean_premium": round(float(valid.mean()), 4),
        "market_median_premium": round(float(np.median(valid)), 4),
    }


def build_segment_table(frame: pd.DataFrame, segment_name: str, segment_column: str) -> pd.DataFrame:
    rows = []
    value_order = ordered_unique_values(frame[segment_column])
    price_cols = sorted(price_columns(frame.columns))

    for segment_rank, value in enumerate(value_order, start=1):
        market = segment_market_stats(frame, segment_column, value)
        segment_value = format_segment_value(value)
        if market["segment_row_count"] == 0:
            continue

        for price_col in price_cols:
            insurer = price_col.removeprefix("Insurer_").removesuffix("_price")
            if pd.isna(value):
                segment_prices = pd.to_numeric(
                    frame.loc[frame[segment_column].isna(), price_col],
                    errors="coerce",
                )
            else:
                segment_prices = pd.to_numeric(
                    frame.loc[frame[segment_column] == value, price_col],
                    errors="coerce",
                )
            quoted = segment_prices.dropna()
            median_premium = float(quoted.median()) if not quoted.empty else np.nan
            price_index = np.nan
            if pd.notna(median_premium) and pd.notna(market["market_median_premium"]) and market["market_median_premium"] != 0:
                price_index = median_premium / float(market["market_median_premium"])

            rows.append(
                {
                    "segment_name": segment_name,
                    "segment_rank": segment_rank,
                    "segment_value": segment_value,
                    "segment_row_count": market["segment_row_count"],
                    "market_non_null_quote_count": market["market_non_null_quote_count"],
                    "market_mean_premium": market["market_mean_premium"],
                    "market_median_premium": market["market_median_premium"],
                    "insurer": insurer,
                    "quote_count": int(quoted.shape[0]),
                    "quote_rate": round(float(quoted.shape[0]) / market["segment_row_count"], 6),
                    "avg_premium": round(float(quoted.mean()), 4) if not quoted.empty else np.nan,
                    "median_premium": round(median_premium, 4) if pd.notna(median_premium) else np.nan,
                    "insurer_price_index_vs_market_median": round(float(price_index), 6) if pd.notna(price_index) else np.nan,
                }
            )

    return pd.DataFrame(rows)


def build_compact_sample(frame: pd.DataFrame) -> pd.DataFrame:
    price_cols = sorted(price_columns(frame.columns))
    deductible_cols = sorted(deductible_columns(frame.columns))
    sample_columns = [
        "quote_id",
        "coverage",
        "contractor_age",
        "segment_driver_age",
        "claim_free_years",
        "segment_claim_free_years",
        "vehicle_planned_annual_mileage",
        "segment_annual_mileage",
        "vehicle_age",
        "segment_vehicle_age",
        "vehicle_value_new",
        "segment_vehicle_estimated_new_value",
        "vehicle_fuel_type",
        "usage",
        "is_driver_owner",
        "postal_code_urban_category",
        "province",
        "postal_code",
        "quoted_insurer_count",
    ] + price_cols + deductible_cols

    available_columns = [column for column in sample_columns if column in frame.columns]
    sample_parts: list[pd.DataFrame] = []
    for index, coverage in enumerate(["mtpl", "limited_casco", "casco"], start=1):
        subset = frame.loc[frame["coverage"] == coverage, available_columns].copy()
        if subset.empty:
            continue
        n = min(COMPACT_SAMPLE_PER_COVERAGE, len(subset))
        sample_parts.append(subset.sample(n=n, random_state=RANDOM_SEED + index))

    sample = pd.concat(sample_parts, ignore_index=True) if sample_parts else frame[available_columns].head(0).copy()
    if "is_driver_owner" in sample.columns:
        sample["is_driver_owner"] = sample["is_driver_owner"].map({True: "yes", False: "no"})
    if "contractor_age" in sample.columns:
        sample["contractor_age"] = sample["contractor_age"].round(1)
    if "postal_code" in sample.columns:
        sample["postal_code"] = format_postal_code(sample["postal_code"])
    if "postal_code_urban_category" in sample.columns:
        sample["postal_code_urban_category"] = (
            pd.to_numeric(sample["postal_code_urban_category"], errors="coerce").astype("Int64").astype("string")
        )
    return sample.sort_values(["coverage", "quote_id"]).reset_index(drop=True)


def build_optional_signal_outputs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    correlation_block = build_median_price_correlations(frame)
    correlation_summary = correlation_block["spearman"].head(CORRELATION_TOP_N).copy()
    correlation_summary["rank"] = np.arange(1, len(correlation_summary) + 1)
    correlation_summary = correlation_summary[["rank", "feature", "correlation", "abs_correlation", "n_pairwise"]]

    feature_proxy_path = TABLES_DIR / "block1_combo_single_feature_impact.csv"
    if feature_proxy_path.is_file():
        feature_proxy = pd.read_csv(feature_proxy_path)
    else:
        feature_proxy = correlation_block["eta_squared"].rename(
            columns={"eta_squared_vs_median_price": "eta_squared", "n_non_null": "n_non_null"}
        )
    return correlation_summary, feature_proxy


def write_manifest(files: list[Path], segment_files: list[Path], reference_date: str) -> None:
    manifest = {
        "output_prefix": OUTPUT_PREFIX,
        "reference_date": reference_date,
        "files": [str(path) for path in files],
        "segment_files": [str(path) for path in segment_files],
        "notes": {
            "price_index_definition": "insurer median premium divided by the all-insurer market median premium within the same segment",
            "postal_area_definition": "two-digit postal_code from block1",
            "model_importance_outputs": "not generated because no persisted trained-model artifact directory was found; correlation-style outputs are included instead",
        },
    }
    manifest_path = TABLES_DIR / f"{OUTPUT_PREFIX}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    base_frame, metadata = preprocess_block1()
    frame = add_requested_segment_columns(base_frame)
    frame["quoted_insurer_count"] = frame[price_columns(frame.columns)].notna().sum(axis=1)

    segment_specs = [
        ("coverage_type", "segment_coverage_type"),
        ("driver_age", "segment_driver_age"),
        ("claim_free_years", "segment_claim_free_years"),
        ("annual_mileage", "segment_annual_mileage"),
        ("vehicle_age", "segment_vehicle_age"),
        ("vehicle_estimated_new_value", "segment_vehicle_estimated_new_value"),
        ("fuel_type", "segment_fuel_type"),
        ("usage_type", "segment_usage_type"),
        ("owner_driver_flag", "segment_owner_driver_flag"),
        ("urban_category", "segment_urban_category"),
        ("region", "segment_region"),
        ("province", "segment_province"),
        ("postal_area", "segment_postal_area"),
    ]

    file_outputs: list[Path] = []
    segment_outputs: list[Path] = []

    column_summary = build_column_summary(base_frame)
    column_summary_path = output_path("column_summary")
    column_summary.to_csv(column_summary_path, index=False)
    file_outputs.append(column_summary_path)

    quote_counts = build_quote_count_summary(frame)
    quote_counts_path = output_path("quote_counts_by_insurer")
    quote_counts.to_csv(quote_counts_path, index=False)
    file_outputs.append(quote_counts_path)

    premium_summary = summarize_insurer_numeric(frame, value_kind="premium")
    premium_summary_path = output_path("premium_summary_by_insurer")
    premium_summary.to_csv(premium_summary_path, index=False)
    file_outputs.append(premium_summary_path)

    deductible_summary = summarize_insurer_numeric(frame, value_kind="deductible")
    deductible_summary_path = output_path("deductible_summary_by_insurer")
    deductible_summary.to_csv(deductible_summary_path, index=False)
    file_outputs.append(deductible_summary_path)

    for segment_name, segment_column in segment_specs:
        if segment_column not in frame.columns:
            continue
        segment_table = build_segment_table(frame, segment_name, segment_column)
        segment_path = output_path(f"segment_{segment_name}")
        segment_table.to_csv(segment_path, index=False)
        file_outputs.append(segment_path)
        segment_outputs.append(segment_path)

    compact_sample = build_compact_sample(frame)
    compact_sample_path = output_path("compact_sample")
    compact_sample.to_csv(compact_sample_path, index=False)
    file_outputs.append(compact_sample_path)

    correlation_summary, feature_proxy = build_optional_signal_outputs(base_frame)
    correlation_summary_path = output_path("median_price_spearman_top")
    correlation_summary.to_csv(correlation_summary_path, index=False)
    file_outputs.append(correlation_summary_path)

    feature_proxy_path = output_path("feature_signal_proxy")
    feature_proxy.to_csv(feature_proxy_path, index=False)
    file_outputs.append(feature_proxy_path)

    write_manifest(file_outputs, segment_outputs, metadata["reference_date"])

    print(f"Wrote {len(file_outputs)} CSV outputs under {TABLES_DIR}")
    for path in file_outputs:
        print(path)


if __name__ == "__main__":
    main()
