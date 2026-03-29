#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

try:
    from eda_block1_common import ROOT_DIR, TABLES_DIR, apply_locked_preprocessing
    from validation_utils import (
        DEFAULT_RANDOM_SEED,
        locked_block1_for_validation,
        mae_on_non_null,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import ROOT_DIR, TABLES_DIR, apply_locked_preprocessing
    from scripts.validation_utils import (
        DEFAULT_RANDOM_SEED,
        locked_block1_for_validation,
        mae_on_non_null,
    )


BASELINE_PARAMS = {
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "iterations": 300,
    "learning_rate": 0.1,
    "depth": 6,
    "random_seed": DEFAULT_RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
}

TUNED_PARAMS = {
    "loss_function": "MAE",
    "eval_metric": "MAE",
    "iterations": 1500,
    "learning_rate": 0.03,
    "depth": 8,
    "l2_leaf_reg": 3,
    "early_stopping_rounds": 100,
    "random_seed": DEFAULT_RANDOM_SEED,
    "verbose": False,
    "allow_writing_files": False,
}

PER_INSURER_OVERRIDES: dict[str, dict] = {}

NAMED_PARAM_PRESETS = {
    "baseline": BASELINE_PARAMS,
    "tuned": TUNED_PARAMS,
}

DEFAULT_POLICY_PATH = TABLES_DIR / "preprocessing_column_policy.csv"
DEFAULT_FINAL_MODEL_ROOT = ROOT_DIR / "artifacts" / "models"
DEFAULT_SUBMISSIONS_DIR = ROOT_DIR / "submissions"
ALL_DEDUCTIBLE_COLUMNS = [f"Insurer_{letter}_deductible" for letter in "ABCDEFGHIJK"]

DEFAULT_FEATURE_VARIANT = "raw_derived_deductible_with_sparse"
CURRENT_DEFAULT_VARIANT = DEFAULT_FEATURE_VARIANT
FEATURE_VARIANT_ORDER = [
    "raw_only",
    "raw_plus_deductible",
    "raw_plus_derived",
    "raw_derived_deductible",
    "raw_derived_deductible_no_sparse",
    "raw_derived_deductible_with_sparse",
    "raw_derived_deductible_aggregated",
    "raw_derived_deductible_no_sparse_aggregated",
    "engineered_v1",
    "engineered_v1_all_deductibles",
    "engineered_v1_all_deductibles_no_sparse",
]
FEATURE_VARIANT_SPECS = {
    "raw_only": {
        "uses_deductible": False,
        "uses_derived": False,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": False,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "raw_plus_deductible": {
        "uses_deductible": True,
        "uses_derived": False,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": False,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "raw_plus_derived": {
        "uses_deductible": False,
        "uses_derived": True,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": False,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "raw_derived_deductible": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": False,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "raw_derived_deductible_no_sparse": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": False,
        "uses_duplicate_aggregation": False,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "raw_derived_deductible_with_sparse": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": False,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "raw_derived_deductible_aggregated": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": True,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "raw_derived_deductible_no_sparse_aggregated": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": False,
        "uses_duplicate_aggregation": True,
        "uses_engineered": False,
        "uses_all_deductibles": False,
    },
    "engineered_v1": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": False,
        "uses_engineered": True,
        "uses_all_deductibles": False,
    },
    "engineered_v1_all_deductibles": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": True,
        "uses_duplicate_aggregation": False,
        "uses_engineered": True,
        "uses_all_deductibles": True,
    },
    "engineered_v1_all_deductibles_no_sparse": {
        "uses_deductible": True,
        "uses_derived": True,
        "uses_sparse_columns": False,
        "uses_duplicate_aggregation": False,
        "uses_engineered": True,
        "uses_all_deductibles": True,
    },
}

INSURER_DIAGNOSTIC_DEFAULTS = {
    "log_ratio_threshold": 8.0,
    "outlier_share_threshold": 0.01,
    "coverage_median_spread_ratio_threshold": 1.35,
    "coverage_min_rows_for_split": 500,
    "outlier_iqr_multiplier": 3.0,
}

TARGET_TRANSFORM_VARIANTS = {
    "raw": {"log_target": False, "robust_tail_weighting": False},
    "log1p": {"log_target": True, "robust_tail_weighting": False},
    "robust_tail": {"log_target": False, "robust_tail_weighting": True},
}

FEATURE_FAMILY_ORDER = [
    "risk_core",
    "vehicle_core",
    "geo_core",
    "deductible_core",
    "engineered_core",
    "other",
]
MANDATORY_CORE_FEATURES = {
    "payment_frequency",
    "contractor_age",
    "claim_free_years",
    "coverage",
}


def classify_feature_family(column: str) -> str:
    if column.startswith("fe_"):
        return "engineered_core"
    if column.startswith("Insurer_") and column.endswith("_deductible"):
        return "deductible_core"
    if (
        column.startswith("postal_code_")
        or column.startswith("municipality")
        or column == "province"
    ):
        return "geo_core"
    if column.startswith("vehicle_"):
        return "vehicle_core"
    if column in {
        "payment_frequency",
        "contractor_age",
        "claim_free_years",
        "coverage",
        "is_driver_owner",
    }:
        return "risk_core"
    return "other"


def split_feature_families(feature_columns: list[str]) -> dict[str, list[str]]:
    families = {name: [] for name in FEATURE_FAMILY_ORDER}
    for column in feature_columns:
        family = classify_feature_family(column)
        if family not in families:
            families[family] = []
        families[family].append(column)
    return {name: cols for name, cols in families.items() if cols}


def insurer_missing_feature_candidates(
    insurer_frame: pd.DataFrame,
    feature_columns: list[str],
    missing_threshold: float = 0.85,
) -> list[str]:
    candidates: list[str] = []
    for column in feature_columns:
        if column not in insurer_frame.columns:
            continue
        if column in MANDATORY_CORE_FEATURES:
            continue
        missing_ratio = float(insurer_frame[column].isna().mean())
        if missing_ratio >= missing_threshold:
            candidates.append(column)
    return candidates


def load_training_frame_with_folds() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    frame, metadata, policy = locked_block1_for_validation()
    fold_table = pd.read_csv(TABLES_DIR / "block1_grouped_cv_folds.csv")
    merged = frame.merge(fold_table, on="quote_id", how="inner")
    return merged, metadata, policy


def load_locked_policy(policy_path: Path | None = None) -> tuple[pd.DataFrame, Path]:
    resolved_path = policy_path or DEFAULT_POLICY_PATH
    policy = pd.read_csv(resolved_path)
    return policy, resolved_path


def load_locked_block(
    block_name: str,
    policy_path: Path | None = None,
) -> tuple[pd.DataFrame, dict, pd.DataFrame, Path]:
    policy, resolved_policy_path = load_locked_policy(policy_path)
    frame, metadata, applied_policy = apply_locked_preprocessing(block_name, policy=policy)
    return frame, metadata, applied_policy, resolved_policy_path


def load_final_training_frame(policy_path: Path | None = None) -> tuple[pd.DataFrame, dict, pd.DataFrame, Path]:
    return load_locked_block("block1", policy_path=policy_path)


def feature_variant_spec(variant_id: str = DEFAULT_FEATURE_VARIANT) -> dict:
    if variant_id not in FEATURE_VARIANT_SPECS:
        raise ValueError(f"Unknown feature variant: {variant_id}")
    return FEATURE_VARIANT_SPECS[variant_id]


def available_feature_variants() -> list[str]:
    return FEATURE_VARIANT_ORDER.copy()


def available_target_transform_variants() -> list[str]:
    return sorted(TARGET_TRANSFORM_VARIANTS.keys())


def unique_preserving_order(columns: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for column in columns:
        if column not in seen:
            seen.add(column)
            output.append(column)
    return output


def raw_profile_feature_columns(metadata: dict) -> list[str]:
    return metadata["kept_raw_feature_columns"]


def baseline_feature_columns(
    metadata: dict,
    insurer: str,
    variant_id: str = DEFAULT_FEATURE_VARIANT,
    frame: pd.DataFrame | None = None,
) -> list[str]:
    spec = feature_variant_spec(variant_id)
    review_columns = set(metadata["review_columns_kept"])
    raw_columns = [
        column
        for column in metadata["kept_raw_feature_columns"]
        if spec["uses_sparse_columns"] or column not in review_columns
    ]
    derived_columns = metadata["kept_derived_columns"] if spec["uses_derived"] else []
    feature_columns = [*raw_columns, *derived_columns]
    if spec.get("uses_all_deductibles"):
        for dc in ALL_DEDUCTIBLE_COLUMNS:
            if frame is None or dc in frame.columns:
                feature_columns.append(dc)
    elif spec["uses_deductible"]:
        feature_columns.append(insurer_deductible_column(insurer))
    if spec.get("uses_engineered") and frame is not None:
        fe_columns = [c for c in frame.columns if c.startswith("fe_")]
        feature_columns.extend(fe_columns)
    return unique_preserving_order(feature_columns)


def insurer_target_column(insurer: str) -> str:
    return f"Insurer_{insurer}_price"


def insurer_deductible_column(insurer: str) -> str:
    return f"Insurer_{insurer}_deductible"


def compute_insurer_diagnostics(
    frame: pd.DataFrame,
    insurers: list[str],
    thresholds: dict | None = None,
) -> pd.DataFrame:
    cfg = {**INSURER_DIAGNOSTIC_DEFAULTS, **(thresholds or {})}
    rows: list[dict] = []
    has_coverage = "coverage" in frame.columns

    for insurer in insurers:
        target_column = insurer_target_column(insurer)
        if target_column not in frame.columns:
            continue
        insurer_slice = frame.loc[frame[target_column].notna()].copy()
        target = insurer_slice[target_column]
        if target.empty:
            continue

        p50 = float(target.quantile(0.50))
        p90 = float(target.quantile(0.90))
        p95 = float(target.quantile(0.95))
        p99 = float(target.quantile(0.99))
        q1 = float(target.quantile(0.25))
        q3 = float(target.quantile(0.75))
        iqr = q3 - q1
        outlier_threshold = q3 + float(cfg["outlier_iqr_multiplier"]) * iqr
        outlier_share = float((target > outlier_threshold).mean()) if len(target) else np.nan
        skew_proxy = float(p99 / p50) if p50 and p50 > 0 else np.nan

        coverage_median_spread_ratio = np.nan
        coverage_min_rows = 0
        coverage_level_rows = 0
        coverage_levels = 0
        coverage_median_min = np.nan
        coverage_median_max = np.nan
        coverage_heterogeneity_strong = False
        if has_coverage:
            coverage_stats = (
                insurer_slice.groupby("coverage")
                .agg(
                    n_rows=(target_column, "size"),
                    median_target=(target_column, "median"),
                    mae_proxy=(target_column, lambda values: float((values - values.median()).abs().mean())),
                )
                .reset_index()
            )
            if not coverage_stats.empty:
                coverage_level_rows = int(coverage_stats["n_rows"].sum())
                coverage_levels = int(len(coverage_stats))
                coverage_min_rows = int(coverage_stats["n_rows"].min())
                coverage_median_min = float(coverage_stats["median_target"].min())
                coverage_median_max = float(coverage_stats["median_target"].max())
                if coverage_median_min > 0:
                    coverage_median_spread_ratio = float(coverage_median_max / coverage_median_min)
                coverage_heterogeneity_strong = (
                    coverage_median_spread_ratio >= float(cfg["coverage_median_spread_ratio_threshold"])
                    if not pd.isna(coverage_median_spread_ratio)
                    else False
                )

        log_target_candidate = (
            (not pd.isna(skew_proxy) and skew_proxy >= float(cfg["log_ratio_threshold"]))
            or (not pd.isna(outlier_share) and outlier_share >= float(cfg["outlier_share_threshold"]))
        )
        coverage_split_candidate = (
            coverage_heterogeneity_strong and coverage_min_rows >= int(cfg["coverage_min_rows_for_split"])
        )

        rows.append(
            {
                "insurer": insurer,
                "target_column": target_column,
                "n_non_null_targets": int(len(target)),
                "p50": p50,
                "p90": p90,
                "p95": p95,
                "p99": p99,
                "target_max": float(target.max()),
                "target_q1": q1,
                "target_q3": q3,
                "target_iqr": iqr,
                "outlier_threshold_q3_plus_3iqr": outlier_threshold,
                "outlier_share_q3_plus_3iqr": outlier_share,
                "skew_proxy_p99_div_p50": skew_proxy,
                "coverage_levels": coverage_levels,
                "coverage_level_rows": coverage_level_rows,
                "coverage_min_rows": coverage_min_rows,
                "coverage_median_min": coverage_median_min,
                "coverage_median_max": coverage_median_max,
                "coverage_median_spread_ratio": coverage_median_spread_ratio,
                "threshold_log_ratio": float(cfg["log_ratio_threshold"]),
                "threshold_outlier_share": float(cfg["outlier_share_threshold"]),
                "threshold_coverage_median_spread_ratio": float(cfg["coverage_median_spread_ratio_threshold"]),
                "threshold_coverage_min_rows": int(cfg["coverage_min_rows_for_split"]),
                "log_target_candidate": bool(log_target_candidate),
                "coverage_split_candidate": bool(coverage_split_candidate),
                "single_model_fallback": bool(not coverage_split_candidate),
            }
        )

    return pd.DataFrame(rows).sort_values("insurer").reset_index(drop=True)


def insurer_model_spec(metadata: dict, insurer: str) -> dict:
    target_column = insurer_target_column(insurer)
    deductible_column = insurer_deductible_column(insurer)
    feature_columns = baseline_feature_columns(metadata, insurer, variant_id=DEFAULT_FEATURE_VARIANT)
    return {
        "insurer": insurer,
        "target_column": target_column,
        "deductible_column": deductible_column,
        "feature_columns": feature_columns,
    }


def _prepare_catboost_features(frame: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    missing_columns = [column for column in feature_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")
    features = frame[feature_columns].copy()
    cat_features: list[str] = []

    for column in features.columns:
        series = features[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            features[column] = series.dt.strftime("%Y-%m-%d").fillna("<NA>")
            cat_features.append(column)
        elif pd.api.types.is_bool_dtype(series):
            features[column] = series.astype("float64")
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) or pd.api.types.is_categorical_dtype(series):
            features[column] = series.astype("string").fillna("<NA>")
            cat_features.append(column)
        else:
            features[column] = pd.to_numeric(series, errors="coerce")

    return features, cat_features


def build_train_valid_pools(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    train_weights: np.ndarray | pd.Series | None = None,
    valid_weights: np.ndarray | pd.Series | None = None,
) -> tuple[Pool, Pool, list[str]]:
    train_features, cat_features = _prepare_catboost_features(train_frame, feature_columns)
    valid_features, _ = _prepare_catboost_features(valid_frame, feature_columns)
    train_pool = Pool(
        train_features,
        label=train_frame[target_column],
        cat_features=cat_features,
        weight=train_weights,
    )
    valid_pool = Pool(
        valid_features,
        label=valid_frame[target_column],
        cat_features=cat_features,
        weight=valid_weights,
    )
    return train_pool, valid_pool, cat_features


def build_training_pool(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    train_weights: np.ndarray | pd.Series | None = None,
) -> tuple[Pool, list[str]]:
    features, cat_features = _prepare_catboost_features(frame, feature_columns)
    train_pool = Pool(
        features,
        label=frame[target_column],
        cat_features=cat_features,
        weight=train_weights,
    )
    return train_pool, cat_features


def build_inference_pool(frame: pd.DataFrame, feature_columns: list[str]) -> tuple[Pool, list[str]]:
    features, cat_features = _prepare_catboost_features(frame, feature_columns)
    inference_pool = Pool(features, cat_features=cat_features)
    return inference_pool, cat_features


def aggregate_duplicate_profiles_for_training(
    training_frame: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    raw_profile_columns: list[str],
) -> tuple[pd.DataFrame, dict]:
    required_columns = unique_preserving_order(["quote_id", target_column, *feature_columns, *raw_profile_columns])
    present_columns = [column for column in required_columns if column in training_frame.columns]
    working = training_frame[present_columns].copy()
    group_hash = pd.util.hash_pandas_object(working[raw_profile_columns], index=False).map(
        lambda value: f"{int(value):016x}"
    )
    working["_raw_profile_hash"] = group_hash

    aggregation_map = {"quote_id": "first", target_column: "mean"}
    for column in feature_columns:
        aggregation_map[column] = "first"

    aggregated = (
        working.groupby("_raw_profile_hash", sort=False, as_index=False)
        .agg(aggregation_map)
        .drop(columns=["_raw_profile_hash"])
    )
    aggregated = aggregated[["quote_id", target_column, *feature_columns]].copy()
    stats = {
        "train_rows_before_aggregation": int(len(training_frame)),
        "train_rows_after_aggregation": int(len(aggregated)),
        "rows_removed_by_aggregation": int(len(training_frame) - len(aggregated)),
    }
    return aggregated, stats


def train_single_fold_model(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    params: dict | None = None,
    log_target: bool = False,
    train_weights: np.ndarray | pd.Series | None = None,
    valid_weights: np.ndarray | pd.Series | None = None,
) -> tuple[CatBoostRegressor, np.ndarray, list[str]]:
    params = {**BASELINE_PARAMS, **(params or {})}
    early_stopping = params.pop("early_stopping_rounds", 50)

    if log_target:
        train_frame = train_frame.copy()
        valid_frame = valid_frame.copy()
        train_frame[target_column] = np.log1p(train_frame[target_column])
        valid_frame[target_column] = np.log1p(valid_frame[target_column])

    train_pool, valid_pool, cat_features = build_train_valid_pools(
        train_frame,
        valid_frame,
        feature_columns,
        target_column,
        train_weights=train_weights,
        valid_weights=valid_weights,
    )
    model = CatBoostRegressor(**params)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True, early_stopping_rounds=early_stopping)
    predictions = model.predict(valid_pool)

    if log_target:
        predictions = np.expm1(predictions)
        predictions = np.clip(predictions, 0, None)

    return model, predictions, cat_features


def train_full_insurer_model(
    frame: pd.DataFrame,
    metadata: dict,
    insurer: str,
    params: dict | None = None,
    train_limit: int | None = None,
    variant_id: str = DEFAULT_FEATURE_VARIANT,
) -> tuple[CatBoostRegressor, dict, dict]:
    params = {**BASELINE_PARAMS, **(params or {})}
    spec = insurer_model_spec(metadata, insurer)
    spec["feature_columns"] = baseline_feature_columns(metadata, insurer, variant_id=variant_id, frame=frame)
    target_column = spec["target_column"]
    feature_columns = spec["feature_columns"]
    training_frame = frame.loc[frame[target_column].notna(), ["quote_id", target_column, *feature_columns]].copy()
    if train_limit is not None:
        training_frame = training_frame.head(train_limit).copy()

    train_pool, cat_features = build_training_pool(training_frame, feature_columns, target_column)
    model = CatBoostRegressor(**params)
    model.fit(train_pool)

    training_info = {
        "insurer": insurer,
        "target_column": target_column,
        "deductible_column": spec["deductible_column"],
        "n_training_rows": int(len(training_frame)),
        "n_feature_columns": int(len(feature_columns)),
        "n_categorical_features": int(len(cat_features)),
    }
    return model, spec, training_info


def predict_frame_with_model(
    model: CatBoostRegressor,
    frame: pd.DataFrame,
    feature_columns: list[str],
) -> pd.Series:
    inference_pool, _ = build_inference_pool(frame, feature_columns)
    predictions = model.predict(inference_pool)
    return pd.Series(predictions, index=frame.index)


def artifact_dir_for_prefix(output_prefix: str) -> Path:
    return DEFAULT_FINAL_MODEL_ROOT / output_prefix


def save_model_bundle(
    model: CatBoostRegressor,
    artifact_dir: Path,
    insurer: str,
    model_metadata: dict,
) -> dict:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / f"insurer_{insurer}.cbm"
    metadata_path = artifact_dir / f"insurer_{insurer}.json"
    model.save_model(str(model_path))
    metadata_path.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")
    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
    }


def load_model_bundle(artifact_dir: Path, insurer: str) -> tuple[CatBoostRegressor, dict]:
    model_path = artifact_dir / f"insurer_{insurer}.cbm"
    metadata_path = artifact_dir / f"insurer_{insurer}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    return model, metadata


def build_fold_score_row(
    insurer: str,
    fold_id: int,
    valid_frame: pd.DataFrame,
    target_column: str,
    predictions: np.ndarray,
) -> dict:
    mae, n_scored_rows, abs_error_sum = mae_on_non_null(valid_frame[target_column], pd.Series(predictions, index=valid_frame.index))
    return {
        "fold_id": int(fold_id),
        "insurer": insurer,
        "price_column": target_column,
        "n_scored_rows": n_scored_rows,
        "mae": mae,
        "pooled_contribution_abs_error_sum": abs_error_sum,
    }


def build_oof_rows(
    insurer: str,
    fold_id: int,
    valid_frame: pd.DataFrame,
    target_column: str,
    deductible_column: str,
    predictions: np.ndarray,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "quote_id": valid_frame["quote_id"].to_numpy(),
            "fold_id": int(fold_id),
            "insurer": insurer,
            "target_column": target_column,
            "deductible_column": deductible_column,
            "y_true": valid_frame[target_column].to_numpy(),
            "y_pred": predictions,
        }
    )
    out["abs_error"] = (out["y_true"] - out["y_pred"]).abs()
    return out


def summarize_fold_scores(fold_scores: pd.DataFrame) -> pd.DataFrame:
    insurer_summary = (
        fold_scores.groupby("insurer")
        .agg(
            folds=("fold_id", "nunique"),
            total_scored_rows=("n_scored_rows", "sum"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            abs_error_sum=("pooled_contribution_abs_error_sum", "sum"),
        )
        .reset_index()
        .sort_values("insurer")
    )
    total_abs_error = float(fold_scores["pooled_contribution_abs_error_sum"].sum())
    total_scored_rows = int(fold_scores["n_scored_rows"].sum())
    pooled_mae = total_abs_error / total_scored_rows if total_scored_rows else np.nan

    overall_row = pd.DataFrame(
        [
            {
                "insurer": "OVERALL",
                "folds": int(fold_scores["fold_id"].nunique()),
                "total_scored_rows": total_scored_rows,
                "mean_mae": pooled_mae,
                "std_mae": np.nan,
                "abs_error_sum": total_abs_error,
            }
        ]
    )
    return pd.concat([insurer_summary, overall_row], ignore_index=True)


def verify_oof_coverage(
    oof_predictions: pd.DataFrame,
    frame: pd.DataFrame,
    expected_rows: int | None = None,
) -> dict:
    if expected_rows is None:
        insurers = sorted(oof_predictions["insurer"].unique().tolist())
        price_columns = [f"Insurer_{insurer}_price" for insurer in insurers if f"Insurer_{insurer}_price" in frame.columns]
        expected_rows = 0
        for price_column in price_columns:
            expected_rows += int(frame[price_column].notna().sum())
    duplicate_pairs = int(oof_predictions.duplicated(subset=["quote_id", "insurer"]).sum())
    actual_rows = int(len(oof_predictions))
    return {
        "expected_scored_rows": int(expected_rows),
        "actual_oof_rows": actual_rows,
        "duplicate_quote_insurer_pairs": duplicate_pairs,
        "coverage_matches_expected": expected_rows == actual_rows and duplicate_pairs == 0,
    }


def write_baseline_markdown(
    summary: pd.DataFrame,
    coverage: dict,
    params: dict,
    output_path: Path,
    run_label: str = "CatBoost Baseline",
    scope_lines: list[str] | None = None,
    validation_label: str = "grouped 5-fold CV from `reports/tables/block1_grouped_cv_folds.csv`",
) -> None:
    insurer_rows = summary[summary["insurer"] != "OVERALL"].copy()
    easiest = insurer_rows.sort_values("mean_mae").iloc[0]
    hardest = insurer_rows.sort_values("mean_mae", ascending=False).iloc[0]
    overall = summary[summary["insurer"] == "OVERALL"].iloc[0]
    scope_lines = scope_lines or []

    lines = [
        f"# {run_label}",
        "",
        "## Setup",
        "",
        "- Model family: `CatBoostRegressor`",
        "- One separate model per insurer",
        f"- Validation: {validation_label}",
        f"- Parameters: `{json.dumps(params, sort_keys=True)}`",
    ]
    if scope_lines:
        lines.extend(["", "## Scope", "", *scope_lines])
    lines.extend(
        [
            "",
            "## Results",
            "",
            f"- Pooled grouped-CV MAE: `{overall['mean_mae']:.6f}`",
            f"- Easiest insurer by mean MAE: `{easiest['insurer']}` at `{easiest['mean_mae']:.6f}`",
            f"- Hardest insurer by mean MAE: `{hardest['insurer']}` at `{hardest['mean_mae']:.6f}`",
            "",
            "## OOF Coverage",
            "",
            f"- Expected scored insurer-row pairs: `{coverage['expected_scored_rows']}`",
            f"- Actual OOF prediction rows: `{coverage['actual_oof_rows']}`",
            f"- Duplicate quote/insurer prediction pairs: `{coverage['duplicate_quote_insurer_pairs']}`",
            f"- Coverage matches expectation: `{coverage['coverage_matches_expected']}`",
            "",
            "## Notes",
            "",
            "- This is the first simple grouped-CV baseline and is meant to establish a trustworthy benchmark rather than a tuned final model.",
            "- Review-band sparse columns remain included because the locked preprocessing contract keeps them for baseline v1.",
            "- Exact duplicate dropping was not applied in this first baseline.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
