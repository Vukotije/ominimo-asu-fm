#!/usr/bin/env python3
"""Apply locked column policy across all blocks, check alignment, and write preprocessing contract."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from eda_block1_common import (
    BLOCK_PATHS,
    DROP_MISSING_THRESHOLD,
    IDENTIFIER_COLUMNS,
    REPORTS_DIR,
    REVIEW_MISSING_THRESHOLD,
    TABLES_DIR,
    apply_locked_preprocessing,
    build_locked_column_policy,
    column_family,
    deductible_columns,
    ensure_output_dirs,
    load_block_csv,
)


def build_block_summary(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    rows = []
    derived_set = set(metadata["kept_derived_columns"])
    for column in frame.columns:
        rows.append(
            {
                "block_name": metadata["block_name"],
                "column": column,
                "column_family": column_family(column, list(derived_set)),
                "missing_ratio": round(float(frame[column].isna().mean()), 6),
                "n_unique": int(frame[column].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(["column_family", "column"])


def write_block_markdown(frame: pd.DataFrame, metadata: dict, output_path: Path) -> None:
    summary = build_block_summary(frame, metadata)
    top_missing = summary[summary["column_family"] != "target_price"].sort_values(
        ["missing_ratio", "column"], ascending=[False, True]
    ).head(10)
    lines = [
        f"# {metadata['block_name'].capitalize()} Locked Preprocessing Summary",
        "",
        f"- Source file: `{metadata['source_path']}`",
        f"- Rows: `{metadata['row_count']:,}`",
        f"- Columns after preprocessing: `{metadata['column_count_after_preprocessing']}`",
        f"- Identifier columns: `{', '.join(metadata['identifier_columns'])}`",
        f"- Deductible columns: `{', '.join(metadata['deductible_columns'])}`",
        f"- Target columns present: `{', '.join(metadata['price_columns'])}`",
        f"- Parsed date columns: `{', '.join(metadata['date_columns'])}`",
        f"- Normalized yes/no columns: `{', '.join(metadata['normalized_yes_no_columns'])}`",
        f"- Kept derived columns: `{', '.join(metadata['kept_derived_columns'])}`",
        f"- Dropped columns: `{', '.join(metadata['dropped_columns'])}`",
        f"- Review columns kept: `{', '.join(metadata['review_columns_kept'])}`",
        f"- Reference date proxy: `{metadata['reference_date']}`",
        "",
        "## Top Missing Kept Columns",
        "",
    ]
    for _, row in top_missing.iterrows():
        lines.append(f"- `{row['column']}`: `{row['missing_ratio']:.2%}`")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_alignment_summary(block_metadatas: list[dict]) -> pd.DataFrame:
    reference_features = set(block_metadatas[0]["kept_feature_columns"])
    rows = []
    for metadata in block_metadatas:
        feature_set = set(metadata["kept_feature_columns"])
        rows.append(
            {
                "block_name": metadata["block_name"],
                "feature_count": len(feature_set),
                "deductible_count": len(metadata["deductible_columns"]),
                "target_count": len(metadata["price_columns"]),
                "aligned_with_block1_features": feature_set == reference_features,
                "missing_vs_block1": " | ".join(sorted(reference_features - feature_set)),
                "extra_vs_block1": " | ".join(sorted(feature_set - reference_features)),
            }
        )
    return pd.DataFrame(rows)


def write_contract_markdown(policy: pd.DataFrame, block_metadatas: list[dict]) -> None:
    contract_path = REPORTS_DIR / "preprocessing_contract.md"
    dropped_columns = policy[policy["action"] == "drop"]["column"].tolist()
    review_columns = policy[policy["review_flag"]]["column"].tolist()
    kept_deductibles = block_metadatas[0]["deductible_columns"]
    kept_derived = block_metadatas[0]["kept_derived_columns"]

    lines = [
        "# Preprocessing Contract",
        "",
        "## Locked Decisions",
        "",
        f"- `quote_id` is kept only as an identifier: `{', '.join(IDENTIFIER_COLUMNS)}`",
        f"- Insurer deductibles are kept as model features: `{', '.join(kept_deductibles)}`",
        "- Insurer prices are training targets only and are never used as shared test-time features.",
        "- Known date columns are parsed explicitly with `%d/%m/%Y` and invalid parses become `NaT`.",
        "- Yes/no columns are normalized to booleans.",
        "- Numeric columns remain unscaled for the first baseline.",
        f"- Columns with `100%` missingness or `>{int(DROP_MISSING_THRESHOLD * 100)}%` missingness are dropped by default.",
        f"- Columns between `{int(REVIEW_MISSING_THRESHOLD * 100)}%` and `{int(DROP_MISSING_THRESHOLD * 100)}%` missingness are kept for now but flagged for review.",
        "",
        "## Dropped Columns",
        "",
    ]
    for column in dropped_columns:
        reason = policy.loc[policy["column"] == column, "reason"].iloc[0]
        lines.append(f"- `{column}`: `{reason}`")

    lines.extend(["", "## Kept Derived Columns", ""])
    for column in kept_derived:
        lines.append(f"- `{column}`")

    lines.extend(["", "## Review Columns", ""])
    for column in review_columns:
        lines.append(f"- `{column}`")

    lines.extend(
        [
            "",
            "## Resolved Major Decisions",
            "",
            "- `vehicle_number_plate` is treated as an identifier-like high-cardinality field and dropped.",
            "- The second-driver raw fields are dropped because they are fully missing in `block1`, and `has_second_driver` is not carried forward unless real second-driver data exists.",
            "- Highly sparse postal-code context columns above the drop threshold are removed; columns in the review band are kept only for the first baseline and should be validated empirically later.",
            "- The reference date for derived age and time-delta features remains a dataset-level proxy, so those derived features should be treated as baseline features rather than ground-truth time measurements.",
            "",
            "## Remaining Uncertainties",
            "",
            "- The value of the review-band sparse context columns should be tested empirically in baseline model ablations.",
            "- The proxy reference date may still be weaker than a true quote timestamp if that timestamp exists outside the provided data.",
            "",
            "## Block Alignment",
            "",
        ]
    )

    for metadata in block_metadatas:
        lines.append(
            f"- `{metadata['block_name']}`: `{len(metadata['kept_feature_columns'])}` non-target features after preprocessing."
        )

    contract_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()

    reference_frame = load_block_csv("block1")
    reference_frame, block1_metadata, policy = apply_locked_preprocessing("block1")
    policy_path = TABLES_DIR / "preprocessing_column_policy.csv"
    policy.to_csv(policy_path, index=False)

    block_frames = {"block1": reference_frame}
    block_metadatas = [block1_metadata]

    for block_name in ["block2", "block3"]:
        frame, metadata, _ = apply_locked_preprocessing(block_name, policy=policy)
        block_frames[block_name] = frame
        block_metadatas.append(metadata)

    for block_name, frame in block_frames.items():
        metadata = next(item for item in block_metadatas if item["block_name"] == block_name)
        summary_df = build_block_summary(frame, metadata)
        summary_path = TABLES_DIR / f"{block_name}_locked_preprocessing_summary.csv"
        metadata_path = TABLES_DIR / f"{block_name}_locked_preprocessing_metadata.json"
        markdown_path = TABLES_DIR / f"{block_name}_locked_preprocessing_summary.md"
        summary_df.to_csv(summary_path, index=False)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        write_block_markdown(frame, metadata, markdown_path)

    alignment = build_alignment_summary(block_metadatas)
    alignment_path = TABLES_DIR / "preprocessing_alignment_summary.csv"
    alignment.to_csv(alignment_path, index=False)
    write_contract_markdown(policy, block_metadatas)

    print(f"Wrote {policy_path}")
    print(f"Wrote {alignment_path}")
    print(f"Wrote {REPORTS_DIR / 'preprocessing_contract.md'}")


if __name__ == "__main__":
    main()
