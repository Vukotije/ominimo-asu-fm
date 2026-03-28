#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "block1.csv"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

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


def load_block1_csv() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, dtype=base_dtypes(), low_memory=False)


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


def make_reference_timestamp(frame: pd.DataFrame) -> pd.Timestamp:
    candidate_columns = [
        "vehicle_last_registration_date",
        "vehicle_inspection_report_date",
        "vehicle_first_registration_date",
    ]
    timestamps = []
    for column in candidate_columns:
        if column in frame.columns:
            timestamps.append(frame[column].dropna())

    if timestamps:
        combined = pd.concat(timestamps, axis=0)
        if not combined.empty:
            return combined.max().normalize()

    return pd.Timestamp("2025-12-31")


def years_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    day_delta = (later - earlier).dt.days
    return day_delta / 365.25


def add_derived_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    reference_date = make_reference_timestamp(frame)

    if "contractor_birthdate" in frame.columns:
        frame["contractor_age"] = years_between(
            pd.Series(reference_date, index=frame.index),
            frame["contractor_birthdate"],
        )

    if "second_driver_birthdate" in frame.columns:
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
