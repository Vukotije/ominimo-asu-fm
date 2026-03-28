#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eda_block1_common import (  # noqa: E402
    IDENTIFIER_COLUMNS,
    apply_locked_preprocessing,
    deductible_columns,
    load_block_csv,
    price_columns,
)


MISSING_TOKEN = "__NA__"


@dataclass(frozen=True)
class VariantConfig:
    name: str
    include_derived: bool
    include_sparse_review_columns: bool
    include_insurer_deductible: bool
    aggregate_duplicate_profiles: bool


@dataclass(frozen=True)
class CatBoostConfig:
    iterations: int = 400
    depth: int = 8
    learning_rate: float = 0.05
    l2_leaf_reg: float = 5.0
    random_seed: int = 42


def _normalize_for_hash(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.strftime("%Y-%m-%d").fillna(MISSING_TOKEN)
    return series.astype("string").str.strip().fillna(MISSING_TOKEN)


def build_profile_hashes(raw_frame: pd.DataFrame) -> pd.Series:
    excluded = set(IDENTIFIER_COLUMNS) | set(price_columns(raw_frame.columns))
    profile_columns = [column for column in raw_frame.columns if column not in excluded]
    normalized = raw_frame.loc[:, profile_columns].copy()
    for column in normalized.columns:
        normalized[column] = _normalize_for_hash(normalized[column])

    hash_values = pd.util.hash_pandas_object(normalized, index=False).astype("uint64")
    return hash_values.map(lambda value: hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:16])


def build_group_folds(
    groups: pd.Series,
    n_splits: int = 5,
    random_seed: int = 42,
) -> pd.Series:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    unique_groups = np.array(sorted(groups.dropna().unique().tolist()))
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Not enough unique groups ({len(unique_groups)}) for n_splits={n_splits}."
        )

    rng = np.random.default_rng(random_seed)
    rng.shuffle(unique_groups)

    group_to_fold: dict[str, int] = {}
    for fold_id, fold_groups in enumerate(np.array_split(unique_groups, n_splits)):
        for group in fold_groups:
            group_to_fold[str(group)] = fold_id

    return groups.map(lambda group: group_to_fold[str(group)]).astype(int)


def _derived_columns_from_policy(policy: pd.DataFrame) -> set[str]:
    return set(
        policy[
            (policy["column_family"] == "derived_feature") & (policy["action"] == "keep_feature")
        ]["column"].tolist()
    )


def _base_feature_columns(
    policy: pd.DataFrame,
    include_derived: bool,
    include_sparse_review_columns: bool,
) -> list[str]:
    keep_rows = policy[
        (policy["action"] == "keep_feature")
        & policy["column_family"].isin(["raw_feature", "derived_feature"])
    ].copy()
    if not include_sparse_review_columns:
        keep_rows = keep_rows[~keep_rows["review_flag"]]
    if not include_derived:
        keep_rows = keep_rows[keep_rows["column_family"] != "derived_feature"]
    return sorted(keep_rows["column"].tolist())


def _insurer_columns(frame: pd.DataFrame) -> list[tuple[str, str]]:
    price_cols = sorted(price_columns(frame.columns))
    deductible_cols = set(deductible_columns(frame.columns))
    pairs = []
    for target in price_cols:
        insurer = target.removeprefix("Insurer_").removesuffix("_price")
        deductible = f"Insurer_{insurer}_deductible"
        if deductible not in deductible_cols:
            continue
        pairs.append((target, deductible))
    return pairs


def _is_categorical(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_categorical_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    )


def _prepare_features_for_catboost(
    frame: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    prepared = frame.loc[:, columns].copy()
    cat_cols: list[str] = []

    for column in prepared.columns:
        series = prepared[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            dt_values = series.astype("int64", copy=False).astype("float64")
            dt_values[series.isna()] = np.nan
            prepared[column] = dt_values / 86_400_000_000_000.0
            continue

        if _is_categorical(series):
            prepared[column] = series.astype("string").fillna(MISSING_TOKEN)
            cat_cols.append(column)
            continue

        prepared[column] = pd.to_numeric(series, errors="coerce")

    return prepared, cat_cols


def _aggregate_duplicates(
    frame: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    group_col: str,
) -> pd.DataFrame:
    work = frame.loc[:, [group_col, target_col] + feature_cols].copy()
    agg_rows = []
    for group_value, group_df in work.groupby(group_col, dropna=False):
        row = {group_col: group_value, target_col: float(group_df[target_col].median())}
        for column in feature_cols:
            series = group_df[column]
            if _is_categorical(series):
                mode_values = series.mode(dropna=True)
                row[column] = mode_values.iloc[0] if not mode_values.empty else np.nan
            else:
                row[column] = pd.to_numeric(series, errors="coerce").median()
        agg_rows.append(row)
    return pd.DataFrame(agg_rows)


def _sample_by_profile_hash(
    frame: pd.DataFrame,
    max_rows: int,
    random_seed: int,
) -> pd.DataFrame:
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame

    group_sizes = frame.groupby("profile_hash").size().rename("group_rows").reset_index()
    group_sizes = group_sizes.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    group_sizes["cum_rows"] = group_sizes["group_rows"].cumsum()
    keep_groups = group_sizes[group_sizes["cum_rows"] <= max_rows]["profile_hash"]
    if keep_groups.empty:
        keep_groups = group_sizes.head(1)["profile_hash"]
    selected = frame[frame["profile_hash"].isin(set(keep_groups.tolist()))].copy()
    return selected.reset_index(drop=True)


def _next_progress_mark(
    jobs_done: int,
    jobs_total: int,
    next_mark: int,
    step_pct: int,
) -> int:
    if jobs_total <= 0:
        return next_mark
    done_pct = int((100 * jobs_done) / jobs_total)
    while done_pct >= next_mark:
        print(
            f"[progress] {next_mark}% complete ({jobs_done}/{jobs_total} insurer-fold jobs)",
            flush=True,
        )
        next_mark += step_pct
    return next_mark


def run_grouped_cv(
    variant: VariantConfig,
    catboost_cfg: CatBoostConfig,
    n_splits: int,
    output_dir: Path,
    max_rows: int = 0,
    progress_step_pct: int = 5,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_block1 = load_block_csv("block1")
    frame, metadata, policy = apply_locked_preprocessing("block1")
    frame = frame.copy()

    frame["profile_hash"] = build_profile_hashes(raw_block1)
    frame = _sample_by_profile_hash(
        frame=frame,
        max_rows=max_rows,
        random_seed=catboost_cfg.random_seed,
    )
    print(
        f"[setup] Using {len(frame):,} rows "
        f"({frame['profile_hash'].nunique():,} unique profile hashes) for variant '{variant.name}'.",
        flush=True,
    )
    frame["fold_id"] = build_group_folds(
        frame["profile_hash"],
        n_splits=n_splits,
        random_seed=catboost_cfg.random_seed,
    )

    base_feature_cols = _base_feature_columns(
        policy=policy,
        include_derived=variant.include_derived,
        include_sparse_review_columns=variant.include_sparse_review_columns,
    )
    insurer_pairs = _insurer_columns(frame)
    print(f"[setup] Training {len(insurer_pairs)} insurer models across {n_splits} folds.", flush=True)

    fold_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    jobs_total = len(insurer_pairs) * n_splits
    jobs_done = 0
    step_pct = max(1, int(progress_step_pct))
    next_mark = step_pct

    for target_col, deductible_col in insurer_pairs:
        feature_cols = list(base_feature_cols)
        if variant.include_insurer_deductible and deductible_col in frame.columns:
            feature_cols.append(deductible_col)

        for fold_id in range(n_splits):
            fold_train_mask = frame["fold_id"] != fold_id
            fold_val_mask = frame["fold_id"] == fold_id
            target_mask = frame[target_col].notna()

            train_slice = frame.loc[fold_train_mask & target_mask, :]
            val_slice = frame.loc[fold_val_mask & target_mask, :]
            if train_slice.empty or val_slice.empty:
                jobs_done += 1
                next_mark = _next_progress_mark(
                    jobs_done=jobs_done,
                    jobs_total=jobs_total,
                    next_mark=next_mark,
                    step_pct=step_pct,
                )
                continue

            if variant.aggregate_duplicate_profiles:
                train_slice = _aggregate_duplicates(
                    frame=train_slice,
                    feature_cols=feature_cols,
                    target_col=target_col,
                    group_col="profile_hash",
                )

            X_train, cat_cols = _prepare_features_for_catboost(train_slice, feature_cols)
            X_val, _ = _prepare_features_for_catboost(val_slice, feature_cols)
            y_train = pd.to_numeric(train_slice[target_col], errors="coerce")
            y_val = pd.to_numeric(val_slice[target_col], errors="coerce")

            model = CatBoostRegressor(
                loss_function="MAE",
                eval_metric="MAE",
                iterations=catboost_cfg.iterations,
                depth=catboost_cfg.depth,
                learning_rate=catboost_cfg.learning_rate,
                l2_leaf_reg=catboost_cfg.l2_leaf_reg,
                random_seed=catboost_cfg.random_seed,
                verbose=False,
            )
            model.fit(X_train, y_train, cat_features=cat_cols if cat_cols else None)

            predictions = model.predict(X_val)
            abs_errors = np.abs(y_val.to_numpy() - predictions)
            fold_mae = float(abs_errors.mean())

            fold_rows.append(
                {
                    "variant": variant.name,
                    "target_column": target_col,
                    "fold_id": fold_id,
                    "train_rows": int(len(train_slice)),
                    "validation_rows": int(len(val_slice)),
                    "mae": fold_mae,
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "variant": variant.name,
                        "quote_id": val_slice["quote_id"].to_numpy(),
                        "profile_hash": val_slice["profile_hash"].to_numpy(),
                        "target_column": target_col,
                        "actual": y_val.to_numpy(dtype=float),
                        "prediction": predictions.astype(float),
                        "abs_error": abs_errors.astype(float),
                        "fold_id": fold_id,
                    }
                )
            )
            jobs_done += 1
            next_mark = _next_progress_mark(
                jobs_done=jobs_done,
                jobs_total=jobs_total,
                next_mark=next_mark,
                step_pct=step_pct,
            )

    fold_df = pd.DataFrame(fold_rows).sort_values(["target_column", "fold_id"])
    predictions_df = pd.concat(prediction_frames, ignore_index=True).sort_values(
        ["target_column", "quote_id"]
    )
    if predictions_df.empty:
        raise RuntimeError("No predictions produced. Check training inputs and fold setup.")

    insurer_mae_df = (
        predictions_df.groupby("target_column", as_index=False)["abs_error"].mean().rename(
            columns={"abs_error": "mae"}
        )
    )
    pooled_mae = float(predictions_df["abs_error"].mean())

    folds_out = output_dir / f"{variant.name}_fold_metrics.csv"
    predictions_out = output_dir / f"{variant.name}_oof_predictions.csv"
    insurer_out = output_dir / f"{variant.name}_insurer_mae.csv"
    groups_out = output_dir / "block1_profile_hash_folds.csv"
    summary_out = output_dir / f"{variant.name}_summary.md"

    fold_df.to_csv(folds_out, index=False)
    predictions_df.to_csv(predictions_out, index=False)
    insurer_mae_df.to_csv(insurer_out, index=False)
    frame.loc[:, ["quote_id", "profile_hash", "fold_id"]].to_csv(groups_out, index=False)

    lines = [
        f"# Baseline Summary: {variant.name}",
        "",
        f"- Pooled MAE: `{pooled_mae:.4f}`",
        f"- Variant include derived: `{variant.include_derived}`",
        f"- Variant include sparse review columns: `{variant.include_sparse_review_columns}`",
        f"- Variant include insurer deductible: `{variant.include_insurer_deductible}`",
        f"- Variant aggregate duplicate profiles: `{variant.aggregate_duplicate_profiles}`",
        f"- Total feature columns (common): `{len(base_feature_cols)}`",
        f"- Insurers modeled: `{len(insurer_pairs)}`",
        "",
        "## Per-Insurer MAE",
        "",
    ]
    for _, row in insurer_mae_df.sort_values("target_column").iterrows():
        lines.append(f"- `{row['target_column']}`: `{row['mae']:.4f}`")
    summary_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "fold_metrics": folds_out,
        "oof_predictions": predictions_out,
        "insurer_mae": insurer_out,
        "profile_folds": groups_out,
        "summary": summary_out,
    }


def default_variants() -> list[VariantConfig]:
    return [
        VariantConfig(
            name="raw_only_no_sparse_no_agg",
            include_derived=False,
            include_sparse_review_columns=False,
            include_insurer_deductible=False,
            aggregate_duplicate_profiles=False,
        ),
        VariantConfig(
            name="raw_plus_deductible_no_sparse_no_agg",
            include_derived=False,
            include_sparse_review_columns=False,
            include_insurer_deductible=True,
            aggregate_duplicate_profiles=False,
        ),
        VariantConfig(
            name="raw_derived_deductible_sparse_with_agg",
            include_derived=True,
            include_sparse_review_columns=True,
            include_insurer_deductible=True,
            aggregate_duplicate_profiles=True,
        ),
    ]


def parse_variant_names(items: Iterable[str]) -> list[str]:
    return [item.strip() for item in items if item.strip()]
