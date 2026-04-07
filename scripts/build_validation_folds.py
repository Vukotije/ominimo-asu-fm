#!/usr/bin/env python3
"""Build grouped 5-fold CV assignments on Block 1 using profile hashes."""

from __future__ import annotations

import json

import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs, load_block_csv, price_columns
    from validation_utils import (
        DEFAULT_N_FOLDS,
        DEFAULT_RANDOM_SEED,
        assign_grouped_folds,
        build_validation_spec,
        compute_full_duplicate_hash,
        compute_profile_hash,
        fold_balance_summary,
        insurer_coverage_summary,
        leakage_check,
        locked_block1_for_validation,
        scoring_template,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs, load_block_csv, price_columns
    from scripts.validation_utils import (
        DEFAULT_N_FOLDS,
        DEFAULT_RANDOM_SEED,
        assign_grouped_folds,
        build_validation_spec,
        compute_full_duplicate_hash,
        compute_profile_hash,
        fold_balance_summary,
        insurer_coverage_summary,
        leakage_check,
        locked_block1_for_validation,
        scoring_template,
    )


def build_fold_table(frame: pd.DataFrame, hash_columns: list[str], n_folds: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    profile_hash = compute_profile_hash(frame, hash_columns)
    raw_full_frame = load_block_csv("block1")
    full_duplicate_hash = compute_full_duplicate_hash(raw_full_frame)

    raw_group_sizes = profile_hash.value_counts()
    full_group_sizes = full_duplicate_hash.value_counts()
    fold_assignments = assign_grouped_folds(raw_group_sizes, n_folds=n_folds, random_seed=DEFAULT_RANDOM_SEED)

    fold_table = pd.DataFrame(
        {
            "quote_id": frame["quote_id"],
            "profile_hash": profile_hash,
            "fold_id": profile_hash.map(fold_assignments).astype(int),
            "raw_profile_group_size": profile_hash.map(raw_group_sizes).astype(int),
            "full_duplicate_group_size": full_duplicate_hash.map(full_group_sizes).astype(int),
            "is_exact_duplicate_ex_quoteid": full_duplicate_hash.map(full_group_sizes).gt(1),
        }
    ).sort_values(["fold_id", "quote_id"])

    return fold_table, raw_group_sizes, full_group_sizes


def write_validation_contract(
    spec,
    hash_columns: list[str],
    diagnostics: dict,
    price_cols: list[str],
    n_folds: int,
) -> None:
    contract_path = REPORTS_DIR / "validation_contract.md"
    lines = [
        "# Validation Contract",
        "",
        "## Purpose",
        "",
        "- Provide a leakage-safe local evaluation framework for `block1.csv`.",
        "- Prevent repeated raw profiles from appearing in both train and validation within the same fold.",
        "- Mirror competition scoring with insurer-wise and pooled MAE on non-null target rows only.",
        "",
        "## Locked Decisions",
        "",
        f"- Validation scheme: grouped `{n_folds}`-fold cross-validation.",
        f"- Random seed: `{DEFAULT_RANDOM_SEED}`.",
        "- Group identity is defined by `profile_hash` over raw shared profile columns only.",
        "- `quote_id`, price columns, deductible columns, and derived columns are excluded from the hash.",
        "- Deductibles remain model features later, but they do not define profile identity.",
        "- Derived columns are excluded so hash identity stays stable even if feature engineering evolves.",
        "",
        "## Hash Column Basis",
        "",
        f"- Hash column count: `{len(hash_columns)}`",
        f"- Included hash columns: `{', '.join(hash_columns)}`",
        "",
        "## Explicit Exclusions",
        "",
        f"- Identifier columns: `{', '.join(spec.excluded_identifier_columns)}`",
        f"- Target price columns: `{', '.join(spec.excluded_price_columns)}`",
        f"- Deductible columns: `{', '.join(spec.excluded_deductible_columns)}`",
        f"- Derived columns: `{', '.join(spec.excluded_derived_columns)}`",
        f"- Dropped raw columns from locked preprocessing: `{', '.join(spec.excluded_dropped_columns)}`",
        "",
        "## Leakage Checks",
        "",
        f"- Unique profile hashes assigned to more than one fold: `{diagnostics['hashes_with_multiple_folds']}`",
        f"- Fold row count range: `{diagnostics['min_fold_rows']}` to `{diagnostics['max_fold_rows']}`",
        f"- Fold unique-group count range: `{diagnostics['min_fold_groups']}` to `{diagnostics['max_fold_groups']}`",
        f"- Minimum insurer validation target rows in any fold: `{diagnostics['min_validation_rows_any_insurer_fold']}`",
        f"- Rows that belong to exact duplicate groups excluding `quote_id`: `{diagnostics['rows_in_exact_duplicate_groups_excluding_quote_id']}`",
        "",
        "## Scoring Rules",
        "",
        "- Per-insurer MAE: evaluate only validation rows where that insurer has a non-null target price.",
        "- Pooled MAE: sum absolute errors across all scored insurer-row pairs, then divide by total scored insurer-row pairs.",
        f"- Target columns scored: `{', '.join(price_cols)}`",
        "",
        "## Known Limitations",
        "",
        "- Duplicate raw profiles with different targets still reflect hidden variation that the visible columns cannot separate.",
        "- The fold builder balances total rows greedily; insurer-level imbalance is reported diagnostically rather than optimized in v1.",
        "- Exact duplicate dropping is not part of fold construction and should be tested later as a separate training ablation.",
    ]
    contract_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()

    frame, metadata, policy = locked_block1_for_validation()
    spec = build_validation_spec(frame, metadata, policy)
    hash_columns = spec.hash_columns
    price_cols = price_columns(frame.columns)

    fold_table, raw_group_sizes, full_group_sizes = build_fold_table(
        frame,
        hash_columns=hash_columns,
        n_folds=DEFAULT_N_FOLDS,
    )

    fold_summary = fold_balance_summary(fold_table)
    leak_table = leakage_check(fold_table)
    insurer_summary = insurer_coverage_summary(fold_table, frame, price_cols)
    scoring_schema = scoring_template(sorted(fold_table["fold_id"].unique()), price_cols, insurer_summary)

    hash_columns_table = pd.DataFrame(
        [{"column": column, "column_family": "raw_feature"} for column in hash_columns]
    )
    excluded_columns_table = pd.DataFrame(
        [{"column": column, "exclusion_class": "identifier"} for column in spec.excluded_identifier_columns]
        + [{"column": column, "exclusion_class": "target_price"} for column in spec.excluded_price_columns]
        + [{"column": column, "exclusion_class": "insurer_deductible"} for column in spec.excluded_deductible_columns]
        + [{"column": column, "exclusion_class": "derived_feature"} for column in spec.excluded_derived_columns]
        + [{"column": column, "exclusion_class": "dropped_raw_column"} for column in spec.excluded_dropped_columns]
    ).sort_values(["exclusion_class", "column"])

    fold_table.to_csv(TABLES_DIR / "block1_grouped_cv_folds.csv", index=False)
    fold_summary.to_csv(TABLES_DIR / "block1_grouped_cv_fold_summary.csv", index=False)
    insurer_summary.to_csv(TABLES_DIR / "block1_grouped_cv_insurer_coverage_summary.csv", index=False)
    scoring_schema.to_csv(TABLES_DIR / "block1_grouped_cv_scoring_template.csv", index=False)
    hash_columns_table.to_csv(TABLES_DIR / "block1_grouped_cv_hash_columns.csv", index=False)
    excluded_columns_table.to_csv(TABLES_DIR / "block1_grouped_cv_excluded_hash_columns.csv", index=False)
    leak_table.to_csv(TABLES_DIR / "block1_grouped_cv_leakage_check.csv", index=False)

    diagnostics = {
        "random_seed": DEFAULT_RANDOM_SEED,
        "n_folds": DEFAULT_N_FOLDS,
        "n_rows": int(len(frame)),
        "n_hash_columns": len(hash_columns),
        "n_unique_profile_hashes": int(fold_table["profile_hash"].nunique()),
        "hashes_with_multiple_folds": int((leak_table["n_folds_for_hash"] > 1).sum()),
        "min_fold_rows": int(fold_summary["row_count"].min()),
        "max_fold_rows": int(fold_summary["row_count"].max()),
        "min_fold_groups": int(fold_summary["unique_profile_hash_count"].min()),
        "max_fold_groups": int(fold_summary["unique_profile_hash_count"].max()),
        "min_validation_rows_any_insurer_fold": int(insurer_summary["validation_non_null_target_rows"].min()),
        "max_validation_rows_any_insurer_fold": int(insurer_summary["validation_non_null_target_rows"].max()),
        "rows_in_exact_duplicate_groups_excluding_quote_id": int(fold_table["is_exact_duplicate_ex_quoteid"].sum()),
        "largest_raw_profile_group_size": int(raw_group_sizes.max()),
        "largest_full_duplicate_group_size": int(full_group_sizes.max()),
    }
    (TABLES_DIR / "block1_grouped_cv_run_metadata.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8",
    )
    write_validation_contract(spec, hash_columns, diagnostics, price_cols, DEFAULT_N_FOLDS)

    print(f"Wrote {TABLES_DIR / 'block1_grouped_cv_folds.csv'}")
    print(f"Wrote {TABLES_DIR / 'block1_grouped_cv_fold_summary.csv'}")
    print(f"Wrote {REPORTS_DIR / 'validation_contract.md'}")


if __name__ == "__main__":
    main()
