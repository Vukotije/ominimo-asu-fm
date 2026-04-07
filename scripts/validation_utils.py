#!/usr/bin/env python3
"""Validation primitives: profile hashing, grouped fold assignment, MAE scoring, and leakage checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from eda_block1_common import (
        IDENTIFIER_COLUMNS,
        apply_locked_preprocessing,
        deductible_columns,
        price_columns,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import (
        IDENTIFIER_COLUMNS,
        apply_locked_preprocessing,
        deductible_columns,
        price_columns,
    )


DEFAULT_N_FOLDS = 5
DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class ValidationSpec:
    hash_columns: list[str]
    excluded_identifier_columns: list[str]
    excluded_price_columns: list[str]
    excluded_deductible_columns: list[str]
    excluded_derived_columns: list[str]
    excluded_dropped_columns: list[str]


def locked_block1_for_validation() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    return apply_locked_preprocessing("block1")


def build_validation_spec(frame: pd.DataFrame, metadata: dict, policy: pd.DataFrame) -> ValidationSpec:
    dropped_columns = policy.loc[policy["action"] == "drop", "column"].tolist()
    derived_columns = metadata["kept_derived_columns"]
    hash_columns = sorted(metadata["kept_raw_feature_columns"])
    return ValidationSpec(
        hash_columns=hash_columns,
        excluded_identifier_columns=[column for column in IDENTIFIER_COLUMNS if column in frame.columns],
        excluded_price_columns=price_columns(frame.columns),
        excluded_deductible_columns=deductible_columns(frame.columns),
        excluded_derived_columns=derived_columns,
        excluded_dropped_columns=dropped_columns,
    )


def normalize_hash_frame(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = pd.DataFrame(index=frame.index)
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            normalized[column] = series.dt.strftime("%Y-%m-%d").fillna("<NA>")
        elif pd.api.types.is_bool_dtype(series):
            normalized[column] = series.astype("string").fillna("<NA>")
        else:
            normalized[column] = series.astype("string").fillna("<NA>")
    return normalized


def compute_profile_hash(frame: pd.DataFrame, hash_columns: list[str]) -> pd.Series:
    normalized = normalize_hash_frame(frame[hash_columns])
    hashed = pd.util.hash_pandas_object(normalized, index=False)
    return hashed.map(lambda value: f"{int(value):016x}")


def compute_full_duplicate_hash(frame: pd.DataFrame) -> pd.Series:
    full_columns = [column for column in frame.columns if column != "quote_id"]
    hashed = pd.util.hash_pandas_object(frame[full_columns], index=False)
    return hashed.map(lambda value: f"{int(value):016x}")


def assign_grouped_folds(
    group_sizes: pd.Series,
    n_folds: int = DEFAULT_N_FOLDS,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> pd.Series:
    if group_sizes.empty:
        return pd.Series(dtype="int64")

    rng = np.random.default_rng(random_seed)
    shuffled = group_sizes.sample(frac=1.0, random_state=random_seed)
    shuffled = shuffled.sort_values(ascending=False, kind="stable")

    fold_row_load = np.zeros(n_folds, dtype=np.int64)
    fold_group_load = np.zeros(n_folds, dtype=np.int64)
    assignments: dict[str, int] = {}

    for profile_hash, group_size in shuffled.items():
        candidate_order = np.lexsort(
            (
                rng.integers(0, 1_000_000, size=n_folds),
                fold_group_load,
                fold_row_load,
            )
        )
        chosen_fold = int(candidate_order[0])
        assignments[profile_hash] = chosen_fold
        fold_row_load[chosen_fold] += int(group_size)
        fold_group_load[chosen_fold] += 1

    return pd.Series(assignments, name="fold_id")


def mae_on_non_null(y_true: pd.Series, y_pred: pd.Series) -> tuple[float, int, float]:
    mask = y_true.notna()
    if mask.sum() == 0:
        return (np.nan, 0, 0.0)
    abs_errors = (y_true[mask] - y_pred[mask]).abs()
    return (float(abs_errors.mean()), int(mask.sum()), float(abs_errors.sum()))


def score_price_frame(
    y_true_frame: pd.DataFrame,
    y_pred_frame: pd.DataFrame,
    price_cols: list[str],
) -> tuple[pd.DataFrame, float]:
    rows = []
    total_abs_error = 0.0
    total_scored_rows = 0

    for price_col in price_cols:
        mae, n_rows, abs_error_sum = mae_on_non_null(y_true_frame[price_col], y_pred_frame[price_col])
        insurer = price_col.split("_")[1]
        rows.append(
            {
                "insurer": insurer,
                "price_column": price_col,
                "n_scored_rows": n_rows,
                "mae": mae,
                "pooled_contribution_abs_error_sum": abs_error_sum,
            }
        )
        total_abs_error += abs_error_sum
        total_scored_rows += n_rows

    pooled_mae = float(total_abs_error / total_scored_rows) if total_scored_rows else np.nan
    return pd.DataFrame(rows).sort_values("insurer"), pooled_mae


def leakage_check(fold_table: pd.DataFrame) -> pd.DataFrame:
    return (
        fold_table.groupby("profile_hash")["fold_id"]
        .nunique()
        .reset_index(name="n_folds_for_hash")
        .sort_values(["n_folds_for_hash", "profile_hash"], ascending=[False, True])
    )


def fold_balance_summary(fold_table: pd.DataFrame) -> pd.DataFrame:
    return (
        fold_table.groupby("fold_id")
        .agg(
            row_count=("quote_id", "size"),
            unique_profile_hash_count=("profile_hash", "nunique"),
            exact_duplicate_group_row_count=("is_exact_duplicate_ex_quoteid", "sum"),
            max_raw_profile_group_size=("raw_profile_group_size", "max"),
            max_full_duplicate_group_size=("full_duplicate_group_size", "max"),
        )
        .reset_index()
        .sort_values("fold_id")
    )


def insurer_coverage_summary(fold_table: pd.DataFrame, frame: pd.DataFrame, price_cols: list[str]) -> pd.DataFrame:
    base = fold_table[["quote_id", "fold_id"]].merge(
        frame[["quote_id", *price_cols]],
        on="quote_id",
        how="left",
    )
    rows = []

    for fold_id in sorted(base["fold_id"].unique()):
        is_validation = base["fold_id"] == fold_id
        validation_slice = base[is_validation]
        train_slice = base[~is_validation]
        for price_col in price_cols:
            insurer = price_col.split("_")[1]
            validation_rows = int(validation_slice[price_col].notna().sum())
            train_rows = int(train_slice[price_col].notna().sum())
            rows.append(
                {
                    "fold_id": int(fold_id),
                    "insurer": insurer,
                    "train_non_null_target_rows": train_rows,
                    "validation_non_null_target_rows": validation_rows,
                    "validation_target_share": round(
                        float(validation_rows / len(validation_slice)) if len(validation_slice) else np.nan,
                        6,
                    ),
                }
            )

    return pd.DataFrame(rows).sort_values(["fold_id", "insurer"])


def scoring_template(fold_ids: list[int], price_cols: list[str], coverage_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    coverage_lookup = coverage_summary.set_index(["fold_id", "insurer"])
    for fold_id in fold_ids:
        for price_col in price_cols:
            insurer = price_col.split("_")[1]
            n_scored_rows = int(coverage_lookup.loc[(fold_id, insurer), "validation_non_null_target_rows"])
            rows.append(
                {
                    "fold_id": int(fold_id),
                    "insurer": insurer,
                    "n_scored_rows": n_scored_rows,
                    "mae": np.nan,
                    "pooled_contribution_abs_error_sum": np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values(["fold_id", "insurer"])
