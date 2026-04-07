#!/usr/bin/env python3
"""Shared constants, data loaders, date parsing, and preprocessing utilities for Block 1 EDA and modeling."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
BLOCK_PATHS = {
    "block1": DATA_DIR / "block1.csv",
    "block2": DATA_DIR / "block2.csv",
    "block3": DATA_DIR / "block3.csv",
}
DATA_PATH = BLOCK_PATHS["block1"]
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
IDENTIFIER_COLUMNS = ["quote_id"]
EXPLICIT_DROP_COLUMNS = {
    "vehicle_number_plate",
    "postal_code_houses_built_before_1945_ratio",
    "postal_code_houses_built_45_to_65_ratio",
    "postal_code_houses_built_65_to_75_ratio",
    "postal_code_houses_built_75_to_85_ratio",
    "postal_code_houses_built_85_to_95_ratio",
    "postal_code_houses_built_95_to_05_ratio",
    "postal_code_houses_built_05_to_15_ratio",
}
DROP_MISSING_THRESHOLD = 0.90
REVIEW_MISSING_THRESHOLD = 0.80
BASELINE_DERIVED_COLUMNS = [
    "contractor_age",
    "has_second_driver",
    "second_driver_age",
    "vehicle_age_from_dates",
    "days_since_inspection_report",
    "days_to_inspection_expiry",
]

DATE_COLUMNS = [
    "contractor_birthdate",
    "second_driver_birthdate",
    "vehicle_first_registration_date",
    "vehicle_country_first_registration_date",
    "vehicle_last_registration_date",
    "vehicle_inspection_report_date",
    "vehicle_inspection_expiry_date",
]

YES_NO_VALUES = {"yes": True, "no": False}
PRICE_PATTERN = re.compile(r"^Insurer_([A-K])_price$")
DEDUCTIBLE_PATTERN = re.compile(r"^Insurer_([A-K])_deductible$")

SEGMENT_COLUMNS = [
    "coverage",
    "claim_free_years_bin",
    "contractor_age_bin",
    "vehicle_age_bin",
    "vehicle_value_new_bin",
    "vehicle_planned_annual_mileage_bin",
    "postal_code_urban_category",
]


def ensure_output_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def price_columns(columns: list[str] | pd.Index) -> list[str]:
    return [column for column in columns if PRICE_PATTERN.match(column)]


def deductible_columns(columns: list[str] | pd.Index) -> list[str]:
    return [column for column in columns if DEDUCTIBLE_PATTERN.match(column)]


def base_dtypes() -> dict[str, str]:
    return {column: "string" for column in DATE_COLUMNS}


def block_path(block_name: str) -> Path:
    if block_name not in BLOCK_PATHS:
        raise ValueError(f"Unknown block name: {block_name}")
    return BLOCK_PATHS[block_name]


def load_block_csv(block_name: str) -> pd.DataFrame:
    return pd.read_csv(block_path(block_name), dtype=base_dtypes(), low_memory=False)


def load_block1_csv() -> pd.DataFrame:
    return load_block_csv("block1")


def parse_date_columns(frame: pd.DataFrame) -> pd.DataFrame:
    for column in DATE_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], format="%d/%m/%Y", errors="coerce")
    return frame


def normalize_yes_no_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    normalized_columns: list[str] = []
    for column in frame.columns:
        non_null_values = frame[column].dropna().unique()
        if len(non_null_values) == 0:
            continue
        if set(non_null_values).issubset(YES_NO_VALUES):
            frame[column] = frame[column].map(YES_NO_VALUES).astype("boolean")
            normalized_columns.append(column)
    return frame, normalized_columns


FIXED_REFERENCE_DATE = pd.Timestamp("2026-01-01")


def make_reference_timestamp(frame: pd.DataFrame) -> pd.Timestamp:  # noqa: ARG001
    """Fixed reference date so derived ages are identical across blocks."""
    return FIXED_REFERENCE_DATE


def years_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    day_delta = (later - earlier).dt.days
    return day_delta / 365.25


def add_derived_columns(
    frame: pd.DataFrame,
    include_segment_bins: bool = True,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    reference_date = make_reference_timestamp(frame)

    if "claim_free_years" in frame.columns:
        frame["claim_free_years"] = frame["claim_free_years"].clip(-3, 50)

    if "contractor_birthdate" in frame.columns:
        frame["contractor_age"] = years_between(
            pd.Series(reference_date, index=frame.index),
            frame["contractor_birthdate"],
        )

    if "second_driver_birthdate" in frame.columns and frame["second_driver_birthdate"].notna().any():
        frame["has_second_driver"] = frame["second_driver_birthdate"].notna()
        frame["second_driver_age"] = years_between(
            pd.Series(reference_date, index=frame.index),
            frame["second_driver_birthdate"],
        )

    if "vehicle_first_registration_date" in frame.columns:
        frame["vehicle_age_from_dates"] = years_between(
            pd.Series(reference_date, index=frame.index),
            frame["vehicle_first_registration_date"],
        )

    if "vehicle_inspection_report_date" in frame.columns:
        frame["days_since_inspection_report"] = (
            pd.Series(reference_date, index=frame.index) - frame["vehicle_inspection_report_date"]
        ).dt.days

    if "vehicle_inspection_expiry_date" in frame.columns:
        frame["days_to_inspection_expiry"] = (
            frame["vehicle_inspection_expiry_date"] - pd.Series(reference_date, index=frame.index)
        ).dt.days

    if include_segment_bins:
        add_segment_bins(frame)
    return frame, reference_date


def add_segment_bins(frame: pd.DataFrame) -> pd.DataFrame:
    if "claim_free_years" in frame.columns:
        frame["claim_free_years_bin"] = pd.cut(
            frame["claim_free_years"],
            bins=[-np.inf, -1, 0, 2, 5, 10, 15, np.inf],
            labels=["<0", "0", "1-2", "3-5", "6-10", "11-15", "16+"],
        )

    if "contractor_age" in frame.columns:
        frame["contractor_age_bin"] = pd.cut(
            frame["contractor_age"],
            bins=[0, 24, 34, 44, 54, 64, np.inf],
            labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            include_lowest=True,
        )

    if "vehicle_age" in frame.columns:
        frame["vehicle_age_bin"] = pd.cut(
            frame["vehicle_age"],
            bins=[-np.inf, 3, 7, 12, 20, np.inf],
            labels=["0-3", "4-7", "8-12", "13-20", "21+"],
        )

    if "vehicle_value_new" in frame.columns:
        frame["vehicle_value_new_bin"] = pd.qcut(
            frame["vehicle_value_new"],
            q=5,
            duplicates="drop",
            labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
        )

    if "vehicle_planned_annual_mileage" in frame.columns:
        frame["vehicle_planned_annual_mileage_bin"] = pd.cut(
            frame["vehicle_planned_annual_mileage"],
            bins=[0, 10000, 15000, 20000, 30000, np.inf],
            labels=["0-10k", "10-15k", "15-20k", "20-30k", "30k+"],
            include_lowest=True,
        )

    return frame


def long_price_frame(frame: pd.DataFrame) -> pd.DataFrame:
    price_cols = price_columns(frame.columns)
    melted = frame.melt(
        id_vars=[column for column in frame.columns if column not in price_cols],
        value_vars=price_cols,
        var_name="insurer_price_column",
        value_name="price",
    )
    melted["insurer"] = melted["insurer_price_column"].str.extract(r"Insurer_([A-K])_price")
    return melted


def raw_feature_columns(columns: list[str] | pd.Index) -> list[str]:
    prices = set(price_columns(columns))
    deductibles = set(deductible_columns(columns))
    identifiers = set(IDENTIFIER_COLUMNS)
    return [column for column in columns if column not in identifiers | prices | deductibles]


def column_family(column: str, derived_columns: list[str] | None = None) -> str:
    derived_set = set(derived_columns or [])
    if column in IDENTIFIER_COLUMNS:
        return "identifier"
    if column in derived_set:
        return "derived_feature"
    if PRICE_PATTERN.match(column):
        return "target_price"
    if DEDUCTIBLE_PATTERN.match(column):
        return "insurer_deductible"
    return "raw_feature"


def build_locked_column_policy(frame: pd.DataFrame) -> pd.DataFrame:
    derived_set = {column for column in BASELINE_DERIVED_COLUMNS if column in frame.columns}
    rows = []

    for column in frame.columns:
        series = frame[column]
        family = column_family(column, list(derived_set))
        missing_ratio = float(series.isna().mean())
        n_unique = int(series.nunique(dropna=True))
        action = "keep_feature"
        reason = "kept_for_baseline"
        review_flag = False

        if family == "identifier":
            action = "identifier_only"
            reason = "identifier_not_model_feature"
        elif family == "target_price":
            action = "training_target_only"
            reason = "training_target"
        elif column in EXPLICIT_DROP_COLUMNS:
            action = "drop"
            reason = "identifier_like_high_cardinality"
        elif missing_ratio == 1.0:
            action = "drop"
            reason = "fully_missing"
        elif missing_ratio > DROP_MISSING_THRESHOLD:
            action = "drop"
            reason = "extreme_missingness"
        elif n_unique <= 1:
            action = "drop"
            reason = "constant_feature"
        elif family in {"raw_feature", "derived_feature"} and missing_ratio > REVIEW_MISSING_THRESHOLD:
            review_flag = True
            reason = "high_missingness_review_keep"

        rows.append(
            {
                "column": column,
                "column_family": family,
                "missing_ratio": round(missing_ratio, 6),
                "n_unique": n_unique,
                "action": action,
                "reason": reason,
                "review_flag": review_flag,
            }
        )

    return pd.DataFrame(rows).sort_values(["action", "column_family", "column"])


def apply_locked_preprocessing(
    block_name: str,
    policy: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    frame = load_block_csv(block_name)
    frame = parse_date_columns(frame)
    frame, normalized_columns = normalize_yes_no_columns(frame)
    frame, reference_date = add_derived_columns(frame, include_segment_bins=False)

    if policy is None:
        policy = build_locked_column_policy(frame)

    drop_columns = policy.loc[policy["action"] == "drop", "column"].tolist()
    present_drop_columns = [column for column in drop_columns if column in frame.columns]
    frame = frame.drop(columns=present_drop_columns)

    price_cols = price_columns(frame.columns)
    deductible_cols = deductible_columns(frame.columns)
    identifier_cols = [column for column in IDENTIFIER_COLUMNS if column in frame.columns]
    feature_cols = [column for column in frame.columns if column not in identifier_cols + price_cols]
    kept_raw_columns = policy[
        (policy["column_family"] == "raw_feature") & (policy["action"] == "keep_feature")
    ]["column"].tolist()
    kept_derived_columns = [
        column
        for column in BASELINE_DERIVED_COLUMNS
        if column in frame.columns and column not in price_cols and column not in identifier_cols
    ]
    review_columns = policy[policy["review_flag"]]["column"].tolist()

    metadata = {
        "block_name": block_name,
        "source_path": str(block_path(block_name)),
        "row_count": int(len(frame)),
        "column_count_after_preprocessing": int(frame.shape[1]),
        "identifier_columns": identifier_cols,
        "price_columns": price_cols,
        "deductible_columns": deductible_cols,
        "kept_feature_columns": feature_cols,
        "kept_raw_feature_columns": [column for column in kept_raw_columns if column in frame.columns],
        "kept_derived_columns": kept_derived_columns,
        "dropped_columns": present_drop_columns,
        "review_columns_kept": [column for column in review_columns if column in frame.columns],
        "date_columns": [column for column in DATE_COLUMNS if column in frame.columns],
        "normalized_yes_no_columns": [column for column in normalized_columns if column in frame.columns],
        "reference_date": reference_date.strftime("%Y-%m-%d"),
    }
    return frame, metadata, policy


def eta_squared(category: pd.Series, numeric: pd.Series) -> tuple[float, int]:
    """Correlation ratio eta-squared for categorical vs numeric (0..1)."""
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
