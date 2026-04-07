#!/usr/bin/env python3
"""Run base preprocessing pipeline on Block 1 and save summary artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from eda_block1_common import (
    DATE_COLUMNS,
    TABLES_DIR,
    add_derived_columns,
    block_path,
    deductible_columns,
    ensure_output_dirs,
    load_block_csv,
    normalize_yes_no_columns,
    parse_date_columns,
    price_columns,
)


DERIVED_COLUMNS = [
    "contractor_age",
    "has_second_driver",
    "second_driver_age",
    "vehicle_age_from_dates",
    "days_since_inspection_report",
    "days_to_inspection_expiry",
    "claim_free_years_bin",
    "contractor_age_bin",
    "vehicle_age_bin",
    "vehicle_value_new_bin",
    "vehicle_planned_annual_mileage_bin",
]


def preprocess_block(block_name: str, include_segment_bins: bool = True) -> tuple[pd.DataFrame, dict]:
    frame = load_block_csv(block_name)
    frame = parse_date_columns(frame)
    frame, normalized_columns = normalize_yes_no_columns(frame)
    frame, reference_date = add_derived_columns(frame, include_segment_bins=include_segment_bins)

    metadata = {
        "block_name": block_name,
        "source_path": str(block_path(block_name)),
        "row_count": int(len(frame)),
        "column_count": int(frame.shape[1]),
        "date_columns": [column for column in DATE_COLUMNS if column in frame.columns],
        "normalized_yes_no_columns": normalized_columns,
        "derived_columns": [column for column in DERIVED_COLUMNS if column in frame.columns],
        "price_columns": price_columns(frame.columns),
        "deductible_columns": deductible_columns(frame.columns),
        "reference_date": reference_date.strftime("%Y-%m-%d"),
    }
    return frame, metadata


def preprocess_block1() -> tuple[pd.DataFrame, dict]:
    return preprocess_block("block1")


def build_preprocessing_summary(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    rows = []
    for column in metadata["derived_columns"]:
        rows.append(
            {
                "column": column,
                "kind": "derived",
                "non_null_count": int(frame[column].notna().sum()),
                "missing_ratio": round(float(frame[column].isna().mean()), 6),
            }
        )

    for column in metadata["normalized_yes_no_columns"]:
        rows.append(
            {
                "column": column,
                "kind": "normalized_boolean",
                "non_null_count": int(frame[column].notna().sum()),
                "missing_ratio": round(float(frame[column].isna().mean()), 6),
            }
        )

    for column in metadata["date_columns"]:
        rows.append(
            {
                "column": column,
                "kind": "parsed_date",
                "non_null_count": int(frame[column].notna().sum()),
                "missing_ratio": round(float(frame[column].isna().mean()), 6),
            }
        )

    return pd.DataFrame(rows).sort_values(["kind", "column"])


def write_markdown_summary(metadata: dict) -> None:
    output_path = TABLES_DIR / "block1_preprocessing_summary.md"
    lines = [
        "# Block1 Preprocessing Summary",
        "",
        f"- Source file: `{metadata['source_path']}`",
        f"- Reference date used for derived age and time deltas: `{metadata['reference_date']}`",
        f"- Parsed date columns: `{', '.join(metadata['date_columns'])}`",
        f"- Normalized yes/no columns: `{', '.join(metadata['normalized_yes_no_columns'])}`",
        f"- Derived columns: `{', '.join(metadata['derived_columns'])}`",
        "",
        "## Notes",
        "",
        "- Price columns remain nullable because null means the insurer declined to quote.",
        "- The preprocessing logic is designed to be reused later on Blocks 2 and 3, where price columns are absent.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    frame, metadata = preprocess_block1()

    summary = build_preprocessing_summary(frame, metadata)
    summary_path = TABLES_DIR / "block1_preprocessing_summary.csv"
    metadata_path = TABLES_DIR / "block1_preprocessing_metadata.json"

    summary.to_csv(summary_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_markdown_summary(metadata)

    print(f"Wrote {summary_path}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
