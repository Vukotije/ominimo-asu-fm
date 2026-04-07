#!/usr/bin/env python3
"""Build a column-level schema summary (dtype, missingness, cardinality) for Block 1."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from eda_block1_common import (
    DATA_PATH,
    TABLES_DIR,
    DATE_COLUMNS,
    deductible_columns,
    ensure_output_dirs,
    load_block1_csv,
    price_columns,
)


def column_group(column: str, price_cols: list[str], deductible_cols: list[str]) -> str:
    if column == "quote_id":
        return "identifier"
    if column in price_cols:
        return "target_price"
    if column in deductible_cols:
        return "insurer_deductible"
    return "raw_feature"


def logical_type(series: pd.Series, column: str) -> str:
    if column in DATE_COLUMNS or column.endswith("_date") or column.endswith("_birthdate"):
        return "date_like"
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "numeric"

    non_null_values = series.dropna().unique()
    if len(non_null_values) and set(non_null_values).issubset({"yes", "no"}):
        return "boolean_like"

    cardinality = series.nunique(dropna=True)
    if cardinality <= 20:
        return "categorical"
    return "string_high_cardinality"


def build_schema_summary(frame: pd.DataFrame) -> pd.DataFrame:
    price_cols = price_columns(frame.columns)
    deductible_cols = deductible_columns(frame.columns)
    rows = []

    for column in frame.columns:
        series = frame[column]
        rows.append(
            {
                "column": column,
                "column_group": column_group(column, price_cols, deductible_cols),
                "dtype": str(series.dtype),
                "logical_type": logical_type(series, column),
                "non_null_count": int(series.notna().sum()),
                "missing_count": int(series.isna().sum()),
                "missing_ratio": round(float(series.isna().mean()), 6),
                "n_unique": int(series.nunique(dropna=True)),
                "sample_values": " | ".join(map(str, series.dropna().astype(str).head(3).tolist())),
            }
        )

    schema = pd.DataFrame(rows).sort_values(["column_group", "column"])
    return schema


def write_markdown_summary(
    frame: pd.DataFrame,
    schema: pd.DataFrame,
    output_path: Path,
) -> None:
    price_cols = price_columns(frame.columns)
    deductible_cols = deductible_columns(frame.columns)
    group_counts = schema["column_group"].value_counts().sort_index()
    logical_counts = schema["logical_type"].value_counts().sort_index()
    duplicate_quote_ids = int(frame["quote_id"].duplicated().sum()) if "quote_id" in frame.columns else 0

    lines = [
        "# Block1 Schema Summary",
        "",
        f"- Source file: `{DATA_PATH}`",
        f"- Rows: `{len(frame):,}`",
        f"- Columns: `{frame.shape[1]}`",
        f"- Duplicate `quote_id` rows: `{duplicate_quote_ids}`",
        f"- Target price columns: `{len(price_cols)}`",
        f"- Deductible columns: `{len(deductible_cols)}`",
        "",
        "## Column Groups",
        "",
    ]

    for group_name, count in group_counts.items():
        lines.append(f"- `{group_name}`: `{count}`")

    lines.extend(["", "## Logical Types", ""])
    for logical_name, count in logical_counts.items():
        lines.append(f"- `{logical_name}`: `{count}`")

    lines.extend(
        [
            "",
            "## Target Columns",
            "",
            f"- Prices: `{', '.join(price_cols)}`",
            f"- Deductibles: `{', '.join(deductible_cols)}`",
            "",
            "## Notes",
            "",
            "- Date-like columns are intentionally read as strings first and parsed in preprocessing.",
            "- Missing `Insurer_*_price` values represent `no quote` and should stay missing.",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    frame = load_block1_csv()
    schema = build_schema_summary(frame)

    schema_csv = TABLES_DIR / "block1_schema_summary.csv"
    schema_md = TABLES_DIR / "block1_schema_summary.md"
    schema.to_csv(schema_csv, index=False)
    write_markdown_summary(frame, schema, schema_md)

    print(f"Wrote {schema_csv}")
    print(f"Wrote {schema_md}")


if __name__ == "__main__":
    main()
