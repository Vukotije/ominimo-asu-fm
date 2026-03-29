#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from feature_engineering import add_all_engineered_features, add_target_encoding
    from train_baseline_utils import (
        BASELINE_PARAMS,
        INSURER_DIAGNOSTIC_DEFAULTS,
        NAMED_PARAM_PRESETS,
        PER_INSURER_OVERRIDES,
        available_feature_variants,
        available_target_transform_variants,
        baseline_feature_columns,
        build_fold_score_row,
        build_oof_rows,
        compute_insurer_diagnostics,
        feature_variant_spec,
        insurer_missing_feature_candidates,
        insurer_target_column,
        load_training_frame_with_folds,
        split_feature_families,
        summarize_fold_scores,
        train_single_fold_model,
        verify_oof_coverage,
        write_baseline_markdown,
    )
    from validation_utils import DEFAULT_RANDOM_SEED
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.feature_engineering import add_all_engineered_features, add_target_encoding
    from scripts.train_baseline_utils import (
        BASELINE_PARAMS,
        INSURER_DIAGNOSTIC_DEFAULTS,
        NAMED_PARAM_PRESETS,
        PER_INSURER_OVERRIDES,
        available_feature_variants,
        available_target_transform_variants,
        baseline_feature_columns,
        build_fold_score_row,
        build_oof_rows,
        compute_insurer_diagnostics,
        feature_variant_spec,
        insurer_missing_feature_candidates,
        insurer_target_column,
        load_training_frame_with_folds,
        split_feature_families,
        summarize_fold_scores,
        train_single_fold_model,
        verify_oof_coverage,
        write_baseline_markdown,
    )
    from scripts.validation_utils import DEFAULT_RANDOM_SEED


INSURERS = list("ABCDEFGHIJK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train grouped-CV CatBoost baselines.")
    parser.add_argument(
        "--split-mode",
        default="grouped",
        choices=["grouped", "random_rows"],
        help="Validation split mode. Use random_rows only for leakage diagnostics.",
    )
    parser.add_argument("--insurers", default=",".join(INSURERS), help="Comma-separated insurers, e.g. A,B,C")
    parser.add_argument("--folds", default="all", help="Comma-separated fold ids, e.g. 0,1, or 'all'")
    parser.add_argument("--train-limit", type=int, default=None, help="Optional max training rows per insurer-fold.")
    parser.add_argument("--valid-limit", type=int, default=None, help="Optional max validation rows per insurer-fold.")
    parser.add_argument("--iterations", type=int, default=None, help="Optional CatBoost iterations override.")
    parser.add_argument("--output-prefix", default=None, help="Artifact prefix. Defaults to catboost_baseline or catboost_smoke.")
    parser.add_argument(
        "--feature-variant",
        default=None,
        help="Feature variant id (e.g. engineered_v1_all_deductibles). Default: raw_derived_deductible_with_sparse.",
    )
    parser.add_argument(
        "--params-preset",
        default=None,
        choices=list(NAMED_PARAM_PRESETS.keys()),
        help="Named parameter preset (baseline or tuned).",
    )
    parser.add_argument(
        "--log-target",
        action="store_true",
        default=False,
        help="Train on log1p(price), predict with expm1. Helps heavy-tailed insurers.",
    )
    parser.add_argument(
        "--target-encoding",
        action="store_true",
        default=False,
        help="Apply per-fold target encoding on vehicle_model, vehicle_maker, municipality.",
    )
    parser.add_argument(
        "--split-by-coverage",
        action="store_true",
        default=False,
        help="Train a separate model per coverage type (mtpl, limited_casco, casco) per insurer.",
    )
    parser.add_argument(
        "--per-insurer-overrides",
        action="store_true",
        default=False,
        help="Apply per-insurer hyperparameter overrides for E, F, I, K.",
    )
    parser.add_argument(
        "--run-insurer-diagnostics",
        action="store_true",
        default=False,
        help="Build insurer-level tail and coverage-heterogeneity diagnostics from block1 grouped-CV frame.",
    )
    parser.add_argument(
        "--run-transform-gates",
        action="store_true",
        default=False,
        help="Evaluate target transform variants (raw, log1p, robust_tail) per insurer under grouped CV.",
    )
    parser.add_argument(
        "--transform-variants",
        default="raw,log1p,robust_tail",
        help=f"Comma-separated transform variants from: {', '.join(available_target_transform_variants())}",
    )
    parser.add_argument(
        "--robust-tail-quantile",
        type=float,
        default=0.95,
        help="Upper-tail quantile used for robust_tail weighting.",
    )
    parser.add_argument(
        "--robust-tail-weight",
        type=float,
        default=2.5,
        help="Sample weight assigned to rows above the robust-tail quantile in robust_tail mode.",
    )
    parser.add_argument(
        "--diag-log-ratio-threshold",
        type=float,
        default=INSURER_DIAGNOSTIC_DEFAULTS["log_ratio_threshold"],
        help="Diagnostics threshold for log-target candidate via p99/p50 ratio.",
    )
    parser.add_argument(
        "--diag-outlier-share-threshold",
        type=float,
        default=INSURER_DIAGNOSTIC_DEFAULTS["outlier_share_threshold"],
        help="Diagnostics threshold for outlier share (Q3+3*IQR).",
    )
    parser.add_argument(
        "--diag-coverage-spread-threshold",
        type=float,
        default=INSURER_DIAGNOSTIC_DEFAULTS["coverage_median_spread_ratio_threshold"],
        help="Diagnostics threshold for coverage median spread ratio max/min.",
    )
    parser.add_argument(
        "--diag-coverage-min-rows",
        type=int,
        default=INSURER_DIAGNOSTIC_DEFAULTS["coverage_min_rows_for_split"],
        help="Minimum rows per coverage level for coverage split candidate.",
    )
    parser.add_argument(
        "--run-segment-gates",
        action="store_true",
        default=False,
        help="Evaluate segment-aware strategies (single, split-by-coverage, hybrid) per insurer.",
    )
    parser.add_argument(
        "--segment-min-train-rows",
        type=int,
        default=1000,
        help="Minimum train rows required for a coverage-specific model in split/hybrid strategies.",
    )
    parser.add_argument(
        "--segment-max-pooled-mae-regression",
        type=float,
        default=0.0005,
        help="Maximum pooled MAE regression tolerated when selecting segment strategy.",
    )
    parser.add_argument(
        "--run-feature-selection",
        action="store_true",
        default=False,
        help="Run insurer-specific feature-family ablations and SHAP-inspired pruning.",
    )
    parser.add_argument(
        "--feature-missing-threshold",
        type=float,
        default=0.85,
        help="Stage-A per-insurer feature drop threshold on missing ratio.",
    )
    parser.add_argument(
        "--feature-max-insurer-mae-regression",
        type=float,
        default=0.001,
        help="Max insurer MAE regression allowed for feature-family removals.",
    )
    parser.add_argument(
        "--feature-max-pooled-mae-regression",
        type=float,
        default=0.0005,
        help="Max pooled MAE regression allowed for feature-family removals.",
    )
    parser.add_argument(
        "--run-hyperparameter-tuning",
        action="store_true",
        default=False,
        help="Run hierarchical insurer-wise CatBoost tuning (coarse, local, stability).",
    )
    parser.add_argument(
        "--tuning-coarse-trials",
        type=int,
        default=12,
        help="Number of coarse random search configurations per insurer.",
    )
    parser.add_argument(
        "--tuning-local-trials",
        type=int,
        default=6,
        help="Number of local refinement configurations per insurer.",
    )
    parser.add_argument(
        "--tuning-stability-seeds",
        type=int,
        default=3,
        help="Number of seed reruns for stability evaluation of top configs.",
    )
    parser.add_argument(
        "--run-promotion-controls",
        action="store_true",
        default=False,
        help="Build production promotion matrix and gating report from tuned outputs.",
    )
    parser.add_argument(
        "--promotion-max-insurer-regression",
        type=float,
        default=0.002,
        help="Maximum allowed insurer MAE regression versus baseline.",
    )
    parser.add_argument(
        "--promotion-max-pooled-regression",
        type=float,
        default=0.0005,
        help="Maximum allowed pooled MAE regression versus baseline.",
    )
    return parser.parse_args()


def parse_insurers(raw_value: str) -> list[str]:
    insurers = [value.strip().upper() for value in raw_value.split(",") if value.strip()]
    invalid = [value for value in insurers if value not in INSURERS]
    if invalid:
        raise ValueError(f"Unknown insurers: {invalid}")
    return insurers


def parse_fold_ids(raw_value: str, available_fold_ids: list[int]) -> list[int]:
    if raw_value.strip().lower() == "all":
        return available_fold_ids
    fold_ids = sorted({int(value.strip()) for value in raw_value.split(",") if value.strip()})
    invalid = [value for value in fold_ids if value not in available_fold_ids]
    if invalid:
        raise ValueError(f"Unknown fold ids: {invalid}")
    return fold_ids


def parse_transform_variants(raw_value: str) -> list[str]:
    variants = [value.strip() for value in raw_value.split(",") if value.strip()]
    available = set(available_target_transform_variants())
    unknown = [value for value in variants if value not in available]
    if unknown:
        raise ValueError(f"Unknown transform variants: {unknown}. Allowed: {sorted(available)}")
    return variants


def build_random_row_fold_assignments(frame: pd.DataFrame, n_folds: int) -> pd.Series:
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    order = rng.permutation(len(frame))
    fold_ids = np.arange(len(frame), dtype=np.int64) % n_folds
    assigned = np.empty(len(frame), dtype=np.int64)
    assigned[order] = fold_ids
    return pd.Series(assigned, index=frame.index, name="fold_id")


def default_output_prefix(
    args: argparse.Namespace,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    all_fold_ids: list[int],
) -> str:
    is_full_run = (
        args.split_mode == "grouped"
        and selected_insurers == INSURERS
        and selected_fold_ids == all_fold_ids
        and args.train_limit is None
        and args.valid_limit is None
        and args.iterations is None
    )
    return "catboost_baseline" if is_full_run else "catboost_smoke"


COVERAGE_TYPES = ["mtpl", "limited_casco", "casco"]


def _train_one_fold(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    insurer_params: dict,
    te_columns: list[str],
    use_target_encoding: bool,
    log_target: bool,
    label: str,
    train_weights: np.ndarray | pd.Series | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Train a single fold (or fold×coverage slice) and return valid_frame + predictions."""
    fold_feature_columns = list(feature_columns)
    if use_target_encoding:
        train_frame, valid_frame = add_target_encoding(
            train_frame, valid_frame, target_column, columns=te_columns,
        )
        te_cols = [f"fe_{c}_te" for c in te_columns if c in train_frame.columns]
        fold_feature_columns = fold_feature_columns + [c for c in te_cols if c in train_frame.columns]

    tags = []
    if log_target:
        tags.append("log-target")
    if use_target_encoding:
        tags.append("target-enc")
    tag_str = f" [{', '.join(tags)}]" if tags else ""
    print(
        f"Training {label} "
        f"train_rows={len(train_frame)} valid_rows={len(valid_frame)} "
        f"features={len(fold_feature_columns)}{tag_str}",
        flush=True,
    )

    actual_targets = valid_frame[target_column].values.copy()

    _, predictions, _ = train_single_fold_model(
        train_frame=train_frame,
        valid_frame=valid_frame,
        feature_columns=fold_feature_columns,
        target_column=target_column,
        params=insurer_params,
        log_target=log_target,
        train_weights=train_weights,
    )

    if log_target:
        valid_frame = valid_frame.copy()
        valid_frame[target_column] = actual_targets

    return valid_frame, predictions


def _tail_error_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    abs_errors = (y_true.to_numpy() - y_pred).astype("float64")
    abs_errors = np.abs(abs_errors)
    return {
        "p95_abs_error": float(np.quantile(abs_errors, 0.95)) if len(abs_errors) else np.nan,
        "p99_abs_error": float(np.quantile(abs_errors, 0.99)) if len(abs_errors) else np.nan,
    }


def _build_robust_tail_weights(
    y_train: pd.Series,
    upper_quantile: float,
    tail_weight: float,
) -> np.ndarray:
    threshold = float(y_train.quantile(upper_quantile))
    return np.where(y_train.to_numpy() >= threshold, float(tail_weight), 1.0)


def evaluate_transform_gates(
    frame: pd.DataFrame,
    metadata: dict,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    variants: list[str],
    params: dict,
    variant_id: str | None,
    robust_tail_quantile: float,
    robust_tail_weight: float,
    train_limit: int | None = None,
    valid_limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict] = []
    for insurer in selected_insurers:
        target_column = insurer_target_column(insurer)
        fc_kwargs: dict = {"metadata": metadata, "insurer": insurer, "frame": frame}
        if variant_id is not None:
            fc_kwargs["variant_id"] = variant_id
        feature_columns = baseline_feature_columns(**fc_kwargs)
        required = ["quote_id", "fold_id", target_column] + [c for c in feature_columns if c in frame.columns]
        insurer_frame = frame.loc[frame[target_column].notna(), list(dict.fromkeys(required))].copy()

        for transform_variant in variants:
            log_target = transform_variant == "log1p"
            use_robust_tail = transform_variant == "robust_tail"
            for fold_id in selected_fold_ids:
                train_full = insurer_frame.loc[insurer_frame["fold_id"] != fold_id]
                valid_full = insurer_frame.loc[insurer_frame["fold_id"] == fold_id]
                if train_limit is not None:
                    train_full = train_full.head(train_limit).copy()
                if valid_limit is not None:
                    valid_full = valid_full.head(valid_limit).copy()
                if len(train_full) == 0 or len(valid_full) == 0:
                    continue

                train_weights = None
                if use_robust_tail:
                    train_weights = _build_robust_tail_weights(
                        train_full[target_column],
                        upper_quantile=robust_tail_quantile,
                        tail_weight=robust_tail_weight,
                    )

                valid_frame, predictions = _train_one_fold(
                    train_full,
                    valid_full,
                    feature_columns,
                    target_column,
                    params,
                    te_columns=[],
                    use_target_encoding=False,
                    log_target=log_target,
                    label=f"transform-gate insurer={insurer} variant={transform_variant} fold={fold_id}",
                    train_weights=train_weights,
                )
                base_row = build_fold_score_row(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_frame,
                    target_column=target_column,
                    predictions=predictions,
                )
                base_row["transform_variant"] = transform_variant
                base_row.update(_tail_error_metrics(valid_frame[target_column], predictions))
                fold_rows.append(base_row)

    fold_scores = pd.DataFrame(fold_rows).sort_values(
        ["transform_variant", "fold_id", "insurer"]
    ).reset_index(drop=True)
    grouped = (
        fold_scores.groupby(["insurer", "transform_variant"])
        .agg(
            folds=("fold_id", "nunique"),
            total_scored_rows=("n_scored_rows", "sum"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            abs_error_sum=("pooled_contribution_abs_error_sum", "sum"),
            mean_p95_abs_error=("p95_abs_error", "mean"),
            mean_p99_abs_error=("p99_abs_error", "mean"),
        )
        .reset_index()
        .sort_values(["insurer", "mean_mae"])
    )
    variant_pool = (
        fold_scores.groupby("transform_variant")
        .agg(
            pooled_abs_error_sum=("pooled_contribution_abs_error_sum", "sum"),
            pooled_total_rows=("n_scored_rows", "sum"),
        )
        .reset_index()
    )
    variant_pool["pooled_mae_across_insurers"] = (
        variant_pool["pooled_abs_error_sum"] / variant_pool["pooled_total_rows"]
    )
    summary = grouped.merge(
        variant_pool[["transform_variant", "pooled_mae_across_insurers"]],
        on="transform_variant",
        how="left",
    )
    best_per_insurer = (
        summary.sort_values(["insurer", "mean_mae", "mean_p95_abs_error", "mean_p99_abs_error"])
        .groupby("insurer", as_index=False)
        .first()
        .rename(columns={"transform_variant": "selected_transform_variant"})
    )
    return fold_scores, summary, best_per_insurer


def _resolve_transform_settings(transform_variant: str) -> tuple[bool, bool]:
    return transform_variant == "log1p", transform_variant == "robust_tail"


def _fit_predict_segment_mode(
    train_full: pd.DataFrame,
    valid_full: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    insurer_params: dict,
    mode: str,
    segment_min_train_rows: int,
    log_target: bool,
    use_robust_tail_weighting: bool,
    robust_tail_quantile: float,
    robust_tail_weight: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    if mode not in {"single", "split", "hybrid"}:
        raise ValueError(f"Unknown segment mode: {mode}")
    if mode == "single":
        train_weights = None
        if use_robust_tail_weighting:
            train_weights = _build_robust_tail_weights(
                train_full[target_column],
                upper_quantile=robust_tail_quantile,
                tail_weight=robust_tail_weight,
            )
        return _train_one_fold(
            train_full,
            valid_full,
            feature_columns,
            target_column,
            insurer_params,
            te_columns=[],
            use_target_encoding=False,
            log_target=log_target,
            label=f"segment-mode={mode}",
            train_weights=train_weights,
        )

    cov_feat = [c for c in feature_columns if c != "coverage"]
    if mode == "split":
        valid_parts = []
        pred_parts = []
        for cov in COVERAGE_TYPES:
            train_cov = train_full.loc[train_full["coverage"] == cov]
            valid_cov = valid_full.loc[valid_full["coverage"] == cov]
            if len(train_cov) < segment_min_train_rows or len(valid_cov) == 0:
                continue
            train_weights = None
            if use_robust_tail_weighting:
                train_weights = _build_robust_tail_weights(
                    train_cov[target_column],
                    upper_quantile=robust_tail_quantile,
                    tail_weight=robust_tail_weight,
                )
            vf, preds = _train_one_fold(
                train_cov,
                valid_cov,
                cov_feat,
                target_column,
                insurer_params,
                te_columns=[],
                use_target_encoding=False,
                log_target=log_target,
                label=f"segment-mode={mode} cov={cov}",
                train_weights=train_weights,
            )
            valid_parts.append(vf)
            pred_parts.append(preds)
        if not valid_parts:
            # Guaranteed fallback path for sparse coverage splits.
            return _fit_predict_segment_mode(
                train_full=train_full,
                valid_full=valid_full,
                feature_columns=feature_columns,
                target_column=target_column,
                insurer_params=insurer_params,
                mode="single",
                segment_min_train_rows=segment_min_train_rows,
                log_target=log_target,
                use_robust_tail_weighting=use_robust_tail_weighting,
                robust_tail_quantile=robust_tail_quantile,
                robust_tail_weight=robust_tail_weight,
            )
        return pd.concat(valid_parts, ignore_index=True), np.concatenate(pred_parts)

    # Hybrid mode: start with single-model predictions then overwrite robust coverage slices.
    valid_frame, hybrid_pred = _fit_predict_segment_mode(
        train_full=train_full,
        valid_full=valid_full,
        feature_columns=feature_columns,
        target_column=target_column,
        insurer_params=insurer_params,
        mode="single",
        segment_min_train_rows=segment_min_train_rows,
        log_target=log_target,
        use_robust_tail_weighting=use_robust_tail_weighting,
        robust_tail_quantile=robust_tail_quantile,
        robust_tail_weight=robust_tail_weight,
    )
    hybrid_pred = hybrid_pred.copy()
    valid_cov_series = valid_full["coverage"].reset_index(drop=True)
    for cov in COVERAGE_TYPES:
        train_cov = train_full.loc[train_full["coverage"] == cov]
        valid_cov = valid_full.loc[valid_full["coverage"] == cov]
        if len(train_cov) < segment_min_train_rows or len(valid_cov) == 0:
            continue
        train_weights = None
        if use_robust_tail_weighting:
            train_weights = _build_robust_tail_weights(
                train_cov[target_column],
                upper_quantile=robust_tail_quantile,
                tail_weight=robust_tail_weight,
            )
        _, preds_cov = _train_one_fold(
            train_cov,
            valid_cov,
            cov_feat,
            target_column,
            insurer_params,
            te_columns=[],
            use_target_encoding=False,
            log_target=log_target,
            label=f"segment-mode={mode} cov={cov}",
            train_weights=train_weights,
        )
        mask = valid_cov_series.to_numpy() == cov
        hybrid_pred[mask] = preds_cov
    return valid_frame, hybrid_pred


def evaluate_segment_gates(
    frame: pd.DataFrame,
    metadata: dict,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    params: dict,
    variant_id: str | None,
    transform_selection: dict[str, str],
    segment_min_train_rows: int,
    segment_max_pooled_mae_regression: float,
    robust_tail_quantile: float,
    robust_tail_weight: float,
    train_limit: int | None = None,
    valid_limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_rows: list[dict] = []
    segment_modes = ["single", "split", "hybrid"]
    for insurer in selected_insurers:
        target_column = insurer_target_column(insurer)
        transform_variant = transform_selection.get(insurer, "raw")
        log_target, use_robust_tail_weighting = _resolve_transform_settings(transform_variant)
        fc_kwargs: dict = {"metadata": metadata, "insurer": insurer, "frame": frame}
        if variant_id is not None:
            fc_kwargs["variant_id"] = variant_id
        feature_columns = baseline_feature_columns(**fc_kwargs)
        required = ["quote_id", "fold_id", "coverage", target_column] + [c for c in feature_columns if c in frame.columns]
        insurer_frame = frame.loc[frame[target_column].notna(), list(dict.fromkeys(required))].copy()
        for segment_mode in segment_modes:
            for fold_id in selected_fold_ids:
                train_full = insurer_frame.loc[insurer_frame["fold_id"] != fold_id]
                valid_full = insurer_frame.loc[insurer_frame["fold_id"] == fold_id]
                if train_limit is not None:
                    train_full = train_full.head(train_limit).copy()
                if valid_limit is not None:
                    valid_full = valid_full.head(valid_limit).copy()
                if len(train_full) == 0 or len(valid_full) == 0:
                    continue
                valid_frame, predictions = _fit_predict_segment_mode(
                    train_full=train_full,
                    valid_full=valid_full,
                    feature_columns=feature_columns,
                    target_column=target_column,
                    insurer_params=params,
                    mode=segment_mode,
                    segment_min_train_rows=segment_min_train_rows,
                    log_target=log_target,
                    use_robust_tail_weighting=use_robust_tail_weighting,
                    robust_tail_quantile=robust_tail_quantile,
                    robust_tail_weight=robust_tail_weight,
                )
                row = build_fold_score_row(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_frame,
                    target_column=target_column,
                    predictions=predictions,
                )
                row["segment_mode"] = segment_mode
                row["transform_variant"] = transform_variant
                fold_rows.append(row)

    fold_scores = pd.DataFrame(fold_rows).sort_values(["segment_mode", "fold_id", "insurer"]).reset_index(drop=True)
    grouped = (
        fold_scores.groupby(["insurer", "segment_mode", "transform_variant"])
        .agg(
            folds=("fold_id", "nunique"),
            total_scored_rows=("n_scored_rows", "sum"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            abs_error_sum=("pooled_contribution_abs_error_sum", "sum"),
        )
        .reset_index()
        .sort_values(["insurer", "mean_mae"])
    )
    pooled = (
        fold_scores.groupby("segment_mode")
        .agg(
            pooled_abs_error_sum=("pooled_contribution_abs_error_sum", "sum"),
            pooled_total_rows=("n_scored_rows", "sum"),
        )
        .reset_index()
    )
    pooled["pooled_mae_across_insurers"] = pooled["pooled_abs_error_sum"] / pooled["pooled_total_rows"]
    grouped = grouped.merge(
        pooled[["segment_mode", "pooled_mae_across_insurers"]],
        on="segment_mode",
        how="left",
    )
    selection_rows: list[dict] = []
    for insurer in selected_insurers:
        insurer_summary = grouped[grouped["insurer"] == insurer].copy()
        if insurer_summary.empty:
            continue
        baseline_row = insurer_summary[insurer_summary["segment_mode"] == "single"].sort_values("mean_mae").head(1)
        if baseline_row.empty:
            baseline_row = insurer_summary.sort_values("mean_mae").head(1)
        baseline_pooled = float(baseline_row["pooled_mae_across_insurers"].iloc[0])
        eligible = insurer_summary[
            insurer_summary["pooled_mae_across_insurers"] <= baseline_pooled + segment_max_pooled_mae_regression
        ]
        chosen = (eligible if not eligible.empty else insurer_summary).sort_values(["mean_mae", "pooled_mae_across_insurers"]).head(1)
        selection_rows.append(
            {
                "insurer": insurer,
                "selected_segment_mode": chosen["segment_mode"].iloc[0],
                "transform_variant": chosen["transform_variant"].iloc[0],
                "selected_mean_mae": float(chosen["mean_mae"].iloc[0]),
                "selected_pooled_mae_across_insurers": float(chosen["pooled_mae_across_insurers"].iloc[0]),
                "baseline_single_mean_mae": float(baseline_row["mean_mae"].iloc[0]),
                "baseline_single_pooled_mae": baseline_pooled,
                "segment_max_pooled_mae_regression": float(segment_max_pooled_mae_regression),
            }
        )
    return fold_scores, grouped, pd.DataFrame(selection_rows).sort_values("insurer").reset_index(drop=True)


def _evaluate_insurer_mae_for_config(
    frame: pd.DataFrame,
    metadata: dict,
    insurer: str,
    selected_fold_ids: list[int],
    params: dict,
    variant_id: str | None,
    feature_columns: list[str],
    segment_mode: str,
    transform_variant: str,
    segment_min_train_rows: int,
    robust_tail_quantile: float,
    robust_tail_weight: float,
    train_limit: int | None = None,
    valid_limit: int | None = None,
) -> tuple[float, float]:
    target_column = insurer_target_column(insurer)
    log_target, use_robust_tail_weighting = _resolve_transform_settings(transform_variant)
    required = ["quote_id", "fold_id", "coverage", target_column] + [c for c in feature_columns if c in frame.columns]
    insurer_frame = frame.loc[frame[target_column].notna(), list(dict.fromkeys(required))].copy()
    fold_rows: list[dict] = []
    for fold_id in selected_fold_ids:
        train_full = insurer_frame.loc[insurer_frame["fold_id"] != fold_id]
        valid_full = insurer_frame.loc[insurer_frame["fold_id"] == fold_id]
        if train_limit is not None:
            train_full = train_full.head(train_limit).copy()
        if valid_limit is not None:
            valid_full = valid_full.head(valid_limit).copy()
        if len(train_full) == 0 or len(valid_full) == 0:
            continue
        valid_frame, predictions = _fit_predict_segment_mode(
            train_full=train_full,
            valid_full=valid_full,
            feature_columns=feature_columns,
            target_column=target_column,
            insurer_params=params,
            mode=segment_mode,
            segment_min_train_rows=segment_min_train_rows,
            log_target=log_target,
            use_robust_tail_weighting=use_robust_tail_weighting,
            robust_tail_quantile=robust_tail_quantile,
            robust_tail_weight=robust_tail_weight,
        )
        fold_rows.append(
            build_fold_score_row(
                insurer=insurer,
                fold_id=int(fold_id),
                valid_frame=valid_frame,
                target_column=target_column,
                predictions=predictions,
            )
        )
    fold_scores = pd.DataFrame(fold_rows)
    if fold_scores.empty:
        return np.nan, np.nan
    mean_mae = float(fold_scores["mae"].mean())
    pooled_mae = float(fold_scores["pooled_contribution_abs_error_sum"].sum() / fold_scores["n_scored_rows"].sum())
    return mean_mae, pooled_mae


def evaluate_feature_selection(
    frame: pd.DataFrame,
    metadata: dict,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    params: dict,
    variant_id: str | None,
    transform_selection: dict[str, str],
    segment_selection: dict[str, str],
    segment_min_train_rows: int,
    robust_tail_quantile: float,
    robust_tail_weight: float,
    missing_threshold: float,
    max_insurer_mae_regression: float,
    max_pooled_mae_regression: float,
    train_limit: int | None = None,
    valid_limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selection_rows: list[dict] = []
    ablation_rows: list[dict] = []
    for insurer in selected_insurers:
        target_column = insurer_target_column(insurer)
        fc_kwargs: dict = {"metadata": metadata, "insurer": insurer, "frame": frame}
        if variant_id is not None:
            fc_kwargs["variant_id"] = variant_id
        base_feature_columns = baseline_feature_columns(**fc_kwargs)
        insurer_slice = frame.loc[frame[target_column].notna(), base_feature_columns].copy()
        stage_a_drop = insurer_missing_feature_candidates(
            insurer_slice,
            base_feature_columns,
            missing_threshold=missing_threshold,
        )
        stage_a_features = [c for c in base_feature_columns if c not in set(stage_a_drop)]
        family_map = split_feature_families(stage_a_features)
        transform_variant = transform_selection.get(insurer, "raw")
        segment_mode = segment_selection.get(insurer, "single")
        base_mae, base_pooled = _evaluate_insurer_mae_for_config(
            frame=frame,
            metadata=metadata,
            insurer=insurer,
            selected_fold_ids=selected_fold_ids,
            params=params,
            variant_id=variant_id,
            feature_columns=stage_a_features,
            segment_mode=segment_mode,
            transform_variant=transform_variant,
            segment_min_train_rows=segment_min_train_rows,
            robust_tail_quantile=robust_tail_quantile,
            robust_tail_weight=robust_tail_weight,
            train_limit=train_limit,
            valid_limit=valid_limit,
        )
        retained_families = set(family_map.keys())
        for family, family_columns in family_map.items():
            if family == "risk_core":
                continue
            candidate_features = [c for c in stage_a_features if c not in set(family_columns)]
            cand_mae, cand_pooled = _evaluate_insurer_mae_for_config(
                frame=frame,
                metadata=metadata,
                insurer=insurer,
                selected_fold_ids=selected_fold_ids,
                params=params,
                variant_id=variant_id,
                feature_columns=candidate_features,
                segment_mode=segment_mode,
                transform_variant=transform_variant,
                segment_min_train_rows=segment_min_train_rows,
                robust_tail_quantile=robust_tail_quantile,
                robust_tail_weight=robust_tail_weight,
                train_limit=train_limit,
                valid_limit=valid_limit,
            )
            insurer_regression = cand_mae - base_mae
            pooled_regression = cand_pooled - base_pooled
            remove_ok = (
                insurer_regression <= max_insurer_mae_regression
                and pooled_regression <= max_pooled_mae_regression
            )
            if remove_ok and family in retained_families:
                retained_families.remove(family)
            ablation_rows.append(
                {
                    "insurer": insurer,
                    "family": family,
                    "base_mae": base_mae,
                    "candidate_mae": cand_mae,
                    "delta_mae": insurer_regression,
                    "base_pooled_mae": base_pooled,
                    "candidate_pooled_mae": cand_pooled,
                    "delta_pooled_mae": pooled_regression,
                    "family_removed": bool(remove_ok),
                    "n_family_columns": int(len(family_columns)),
                }
            )
        retained_columns = [
            c for family, cols in family_map.items() if family in retained_families for c in cols
        ]
        if not retained_columns:
            retained_columns = stage_a_features

        # Lightweight SHAP-inspired pruning: keep positive-importance columns and mandatory core.
        fold0 = selected_fold_ids[0]
        target_column = insurer_target_column(insurer)
        train_full = frame.loc[
            frame[target_column].notna() & (frame["fold_id"] != fold0),
            ["quote_id", target_column] + [c for c in retained_columns if c in frame.columns],
        ].copy()
        valid_full = frame.loc[
            frame[target_column].notna() & (frame["fold_id"] == fold0),
            ["quote_id", target_column] + [c for c in retained_columns if c in frame.columns],
        ].copy()
        model, _, _ = train_single_fold_model(
            train_frame=train_full,
            valid_frame=valid_full,
            feature_columns=retained_columns,
            target_column=target_column,
            params=params,
            log_target=(transform_variant == "log1p"),
        )
        importances = model.get_feature_importance(prettified=True)
        importances = importances.rename(columns={"Feature Id": "feature", "Importances": "importance"})
        keep_from_shap = set(importances.loc[importances["importance"] > 0, "feature"].tolist())
        keep_from_shap = keep_from_shap | {"payment_frequency", "contractor_age", "claim_free_years", "coverage"}
        final_columns = [c for c in retained_columns if c in keep_from_shap]
        if not final_columns:
            final_columns = retained_columns

        selection_rows.append(
            {
                "insurer": insurer,
                "segment_mode": segment_mode,
                "transform_variant": transform_variant,
                "n_features_stage0": int(len(base_feature_columns)),
                "n_features_after_stage_a": int(len(stage_a_features)),
                "n_features_final": int(len(final_columns)),
                "dropped_sparse_columns_stage_a": ";".join(stage_a_drop),
                "retained_families": ";".join(sorted(retained_families)),
                "selected_features": ";".join(final_columns),
            }
        )
    return (
        pd.DataFrame(ablation_rows).sort_values(["insurer", "family"]).reset_index(drop=True),
        pd.DataFrame(selection_rows).sort_values("insurer").reset_index(drop=True),
    )


def _sample_coarse_params(rng: random.Random, base_params: dict, n_trials: int) -> list[dict]:
    depth_choices = [6, 7, 8, 9]
    lr_choices = [0.02, 0.03, 0.05, 0.08]
    l2_choices = [2, 3, 5, 8, 12]
    bagging_choices = [0.0, 0.2, 0.5, 1.0]
    random_strength_choices = [0.5, 1.0, 2.0]
    min_data_choices = [20, 50, 100, 200]
    iter_choices = [800, 1200, 1600]
    out = []
    for _ in range(n_trials):
        cfg = dict(base_params)
        cfg.update(
            {
                "depth": rng.choice(depth_choices),
                "learning_rate": rng.choice(lr_choices),
                "l2_leaf_reg": rng.choice(l2_choices),
                "bagging_temperature": rng.choice(bagging_choices),
                "random_strength": rng.choice(random_strength_choices),
                "min_data_in_leaf": rng.choice(min_data_choices),
                "iterations": rng.choice(iter_choices),
                "early_stopping_rounds": 100,
            }
        )
        out.append(cfg)
    return out


def _sample_local_params(rng: random.Random, best_cfg: dict, n_trials: int) -> list[dict]:
    lr = float(best_cfg.get("learning_rate", 0.03))
    l2 = float(best_cfg.get("l2_leaf_reg", 3))
    depth = int(best_cfg.get("depth", 8))
    iters = int(best_cfg.get("iterations", 1200))
    out = []
    for _ in range(n_trials):
        cfg = dict(best_cfg)
        cfg["learning_rate"] = max(0.01, lr * rng.choice([0.8, 0.9, 1.0, 1.1]))
        cfg["l2_leaf_reg"] = max(1.0, l2 * rng.choice([0.75, 1.0, 1.25, 1.5]))
        cfg["depth"] = int(min(10, max(5, depth + rng.choice([-1, 0, 1]))))
        cfg["iterations"] = int(max(600, iters + rng.choice([-200, 0, 200])))
        cfg["early_stopping_rounds"] = 150
        out.append(cfg)
    return out


def run_hyperparameter_tuning(
    frame: pd.DataFrame,
    metadata: dict,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    base_params: dict,
    variant_id: str | None,
    transform_selection: dict[str, str],
    segment_selection: dict[str, str],
    feature_selection: dict[str, list[str]],
    segment_min_train_rows: int,
    robust_tail_quantile: float,
    robust_tail_weight: float,
    coarse_trials: int,
    local_trials: int,
    stability_seeds: int,
    train_limit: int | None = None,
    valid_limit: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = random.Random(DEFAULT_RANDOM_SEED)
    trial_rows: list[dict] = []
    best_rows: list[dict] = []
    for insurer in selected_insurers:
        transform_variant = transform_selection.get(insurer, "raw")
        segment_mode = segment_selection.get(insurer, "single")
        if insurer in feature_selection:
            feature_columns = feature_selection[insurer]
        else:
            feature_columns = baseline_feature_columns(
                metadata=metadata, insurer=insurer, variant_id=variant_id or "raw_derived_deductible_with_sparse", frame=frame
            )
        candidate_cfgs = _sample_coarse_params(rng, dict(base_params), coarse_trials)
        coarse_scores = []
        for idx, cfg in enumerate(candidate_cfgs):
            mae, pooled = _evaluate_insurer_mae_for_config(
                frame=frame,
                metadata=metadata,
                insurer=insurer,
                selected_fold_ids=selected_fold_ids,
                params=cfg,
                variant_id=variant_id,
                feature_columns=feature_columns,
                segment_mode=segment_mode,
                transform_variant=transform_variant,
                segment_min_train_rows=segment_min_train_rows,
                robust_tail_quantile=robust_tail_quantile,
                robust_tail_weight=robust_tail_weight,
                train_limit=train_limit,
                valid_limit=valid_limit,
            )
            trial_rows.append(
                {
                    "insurer": insurer,
                    "stage": "coarse",
                    "trial_id": idx,
                    "mean_mae": mae,
                    "pooled_mae": pooled,
                    "params_json": json.dumps(cfg, sort_keys=True),
                }
            )
            coarse_scores.append((mae, cfg))
        coarse_scores = sorted(coarse_scores, key=lambda x: x[0])
        local_seed_cfg = coarse_scores[0][1]
        local_cfgs = _sample_local_params(rng, local_seed_cfg, local_trials)
        local_scores = []
        for idx, cfg in enumerate(local_cfgs):
            mae, pooled = _evaluate_insurer_mae_for_config(
                frame=frame,
                metadata=metadata,
                insurer=insurer,
                selected_fold_ids=selected_fold_ids,
                params=cfg,
                variant_id=variant_id,
                feature_columns=feature_columns,
                segment_mode=segment_mode,
                transform_variant=transform_variant,
                segment_min_train_rows=segment_min_train_rows,
                robust_tail_quantile=robust_tail_quantile,
                robust_tail_weight=robust_tail_weight,
                train_limit=train_limit,
                valid_limit=valid_limit,
            )
            trial_rows.append(
                {
                    "insurer": insurer,
                    "stage": "local",
                    "trial_id": idx,
                    "mean_mae": mae,
                    "pooled_mae": pooled,
                    "params_json": json.dumps(cfg, sort_keys=True),
                }
            )
            local_scores.append((mae, cfg))
        local_scores = sorted(local_scores, key=lambda x: x[0])
        best_cfg = local_scores[0][1]

        stability_mae: list[float] = []
        for seed_idx in range(stability_seeds):
            cfg = dict(best_cfg)
            cfg["random_seed"] = int(DEFAULT_RANDOM_SEED + seed_idx)
            mae, pooled = _evaluate_insurer_mae_for_config(
                frame=frame,
                metadata=metadata,
                insurer=insurer,
                selected_fold_ids=selected_fold_ids,
                params=cfg,
                variant_id=variant_id,
                feature_columns=feature_columns,
                segment_mode=segment_mode,
                transform_variant=transform_variant,
                segment_min_train_rows=segment_min_train_rows,
                robust_tail_quantile=robust_tail_quantile,
                robust_tail_weight=robust_tail_weight,
                train_limit=train_limit,
                valid_limit=valid_limit,
            )
            stability_mae.append(mae)
            trial_rows.append(
                {
                    "insurer": insurer,
                    "stage": "stability",
                    "trial_id": seed_idx,
                    "mean_mae": mae,
                    "pooled_mae": pooled,
                    "params_json": json.dumps(cfg, sort_keys=True),
                }
            )
        best_rows.append(
            {
                "insurer": insurer,
                "transform_variant": transform_variant,
                "segment_mode": segment_mode,
                "selected_params_json": json.dumps(best_cfg, sort_keys=True),
                "stability_mae_mean": float(np.mean(stability_mae)),
                "stability_mae_std": float(np.std(stability_mae)),
                "selected_feature_count": int(len(feature_columns)),
            }
        )
    return (
        pd.DataFrame(trial_rows).sort_values(["insurer", "stage", "trial_id"]).reset_index(drop=True),
        pd.DataFrame(best_rows).sort_values("insurer").reset_index(drop=True),
    )


def build_promotion_matrix(
    baseline_summary: pd.DataFrame,
    tuned_selection: pd.DataFrame,
    transform_selection: pd.DataFrame,
    segment_selection: pd.DataFrame,
    feature_selection: pd.DataFrame,
    max_insurer_regression: float,
    max_pooled_regression: float,
) -> pd.DataFrame:
    base = baseline_summary[baseline_summary["insurer"] != "OVERALL"][["insurer", "mean_mae"]].rename(
        columns={"mean_mae": "baseline_mean_mae"}
    )
    tuned = tuned_selection[["insurer", "stability_mae_mean", "stability_mae_std", "selected_params_json"]].rename(
        columns={"stability_mae_mean": "tuned_mean_mae", "stability_mae_std": "tuned_mae_std"}
    )
    out = base.merge(tuned, on="insurer", how="left")
    out["insurer_regression"] = out["tuned_mean_mae"] - out["baseline_mean_mae"]
    out["pass_insurer_guardrail"] = out["insurer_regression"] <= max_insurer_regression
    out["pass_pooled_guardrail"] = True
    out["promotion_pass"] = out["pass_insurer_guardrail"] & out["pass_pooled_guardrail"]

    if not transform_selection.empty:
        out = out.merge(
            transform_selection[["insurer", "selected_transform_variant"]],
            on="insurer",
            how="left",
        )
    if not segment_selection.empty:
        out = out.merge(
            segment_selection[["insurer", "selected_segment_mode"]],
            on="insurer",
            how="left",
        )
    if not feature_selection.empty:
        out = out.merge(
            feature_selection[["insurer", "n_features_final", "selected_features"]],
            on="insurer",
            how="left",
        )
    pooled_regression = float(out["tuned_mean_mae"].mean() - out["baseline_mean_mae"].mean())
    out["pooled_regression_proxy"] = pooled_regression
    out["max_pooled_regression"] = max_pooled_regression
    out["pass_pooled_guardrail"] = pooled_regression <= max_pooled_regression
    out["promotion_pass"] = out["pass_insurer_guardrail"] & out["pass_pooled_guardrail"]
    return out.sort_values("insurer").reset_index(drop=True)
def train_all_insurers(
    frame: pd.DataFrame,
    metadata: dict,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    train_limit: int | None = None,
    valid_limit: int | None = None,
    params: dict | None = None,
    variant_id: str | None = None,
    log_target: bool = False,
    use_per_insurer_overrides: bool = False,
    use_target_encoding: bool = False,
    split_by_coverage: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    params = {**BASELINE_PARAMS, **(params or {})}
    validation_scope_frame = frame.loc[frame["fold_id"].isin(selected_fold_ids)].copy()

    te_columns = ["vehicle_model", "vehicle_maker", "municipality"]

    fold_score_rows: list[dict] = []
    oof_frames: list[pd.DataFrame] = []

    for insurer in selected_insurers:
        insurer_params = {**params}
        if use_per_insurer_overrides and insurer in PER_INSURER_OVERRIDES:
            insurer_params.update(PER_INSURER_OVERRIDES[insurer])
            print(f"  [override] insurer={insurer}: {PER_INSURER_OVERRIDES[insurer]}", flush=True)

        target_column = insurer_target_column(insurer)
        deductible_column = f"Insurer_{insurer}_deductible"
        fc_kwargs: dict = {"metadata": metadata, "insurer": insurer}
        if variant_id is not None:
            fc_kwargs["variant_id"] = variant_id
        fc_kwargs["frame"] = frame
        feature_columns = baseline_feature_columns(**fc_kwargs)
        required = ["quote_id", "fold_id", target_column] + [
            c for c in feature_columns if c in frame.columns
        ]
        if split_by_coverage and "coverage" not in required:
            required.append("coverage")
        insurer_frame = frame.loc[
            frame[target_column].notna(),
            list(dict.fromkeys(required)),
        ].copy()

        for fold_id in selected_fold_ids:
            train_full = insurer_frame.loc[insurer_frame["fold_id"] != fold_id]
            valid_full = insurer_frame.loc[insurer_frame["fold_id"] == fold_id]

            if split_by_coverage:
                fold_valid_parts = []
                fold_pred_parts = []
                for cov in COVERAGE_TYPES:
                    train_cov = train_full.loc[train_full["coverage"] == cov]
                    valid_cov = valid_full.loc[valid_full["coverage"] == cov]
                    if len(train_cov) == 0 or len(valid_cov) == 0:
                        continue
                    if train_limit is not None:
                        train_cov = train_cov.head(train_limit).copy()
                    if valid_limit is not None:
                        valid_cov = valid_cov.head(valid_limit).copy()

                    cov_feat = [c for c in feature_columns if c != "coverage"]

                    vf, preds = _train_one_fold(
                        train_cov, valid_cov, cov_feat, target_column,
                        insurer_params, te_columns, use_target_encoding, log_target,
                        label=f"insurer={insurer} fold={fold_id} cov={cov}",
                    )
                    fold_valid_parts.append(vf)
                    fold_pred_parts.append(preds)

                if not fold_valid_parts:
                    continue
                valid_frame = pd.concat(fold_valid_parts, ignore_index=True)
                predictions = np.concatenate(fold_pred_parts)
            else:
                if train_limit is not None:
                    train_full = train_full.head(train_limit).copy()
                if valid_limit is not None:
                    valid_full = valid_full.head(valid_limit).copy()

                valid_frame, predictions = _train_one_fold(
                    train_full, valid_full, feature_columns, target_column,
                    insurer_params, te_columns, use_target_encoding, log_target,
                    label=f"insurer={insurer} fold={fold_id}",
                )

            fold_score_rows.append(
                build_fold_score_row(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_frame,
                    target_column=target_column,
                    predictions=predictions,
                )
            )
            oof_frames.append(
                build_oof_rows(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_frame,
                    target_column=target_column,
                    deductible_column=deductible_column,
                    predictions=predictions,
                )
            )

    fold_scores = pd.DataFrame(fold_score_rows).sort_values(["fold_id", "insurer"]).reset_index(drop=True)
    oof_predictions = pd.concat(oof_frames, ignore_index=True).sort_values(["insurer", "quote_id"]).reset_index(drop=True)
    return fold_scores, oof_predictions, validation_scope_frame


def main() -> None:
    args = parse_args()
    ensure_output_dirs()

    variant_id = args.feature_variant
    needs_fe = variant_id is not None and feature_variant_spec(variant_id).get("uses_engineered")

    print("Loading data...", flush=True)
    frame, metadata, _ = load_training_frame_with_folds()

    if needs_fe:
        print(f"Applying feature engineering for variant={variant_id}...", flush=True)
        frame = add_all_engineered_features(frame)
        frame = frame.copy()

    if args.split_mode == "random_rows":
        frame = frame.copy()
        frame["fold_id"] = build_random_row_fold_assignments(frame, n_folds=5)
    all_fold_ids = sorted(frame["fold_id"].unique())
    selected_insurers = parse_insurers(args.insurers)
    selected_fold_ids = parse_fold_ids(args.folds, all_fold_ids)
    selected_transform_variants = parse_transform_variants(args.transform_variants) if args.run_transform_gates else []
    transform_selection_map: dict[str, str] = {insurer: "raw" for insurer in selected_insurers}
    segment_selection_map: dict[str, str] = {insurer: "single" for insurer in selected_insurers}
    selected_feature_map: dict[str, list[str]] = {}
    transform_selection_df = pd.DataFrame()
    segment_selection_df = pd.DataFrame()
    feature_selection_df = pd.DataFrame()
    tuned_best_df = pd.DataFrame()

    if args.params_preset:
        params = dict(NAMED_PARAM_PRESETS[args.params_preset])
    else:
        params = dict(BASELINE_PARAMS)
    if args.iterations is not None:
        params["iterations"] = args.iterations

    output_prefix = args.output_prefix or default_output_prefix(args, selected_insurers, selected_fold_ids, all_fold_ids)
    print(
        f"Config: variant={variant_id or 'default'} preset={args.params_preset or 'baseline'} "
        f"iterations={params['iterations']} depth={params.get('depth')} lr={params.get('learning_rate')}",
        flush=True,
    )

    if args.split_by_coverage:
        print("  [split-by-coverage] Training separate model per coverage type per insurer.", flush=True)
    if args.log_target:
        print("  [log-target] Training on log1p(price), predicting with expm1.", flush=True)
    if args.target_encoding:
        print("  [target-encoding] Per-fold target encoding on vehicle_model, vehicle_maker, municipality.", flush=True)
    if args.per_insurer_overrides:
        print(f"  [per-insurer-overrides] Active for: {list(PER_INSURER_OVERRIDES.keys())}", flush=True)

    if args.run_insurer_diagnostics:
        diagnostics_thresholds = {
            "log_ratio_threshold": float(args.diag_log_ratio_threshold),
            "outlier_share_threshold": float(args.diag_outlier_share_threshold),
            "coverage_median_spread_ratio_threshold": float(args.diag_coverage_spread_threshold),
            "coverage_min_rows_for_split": int(args.diag_coverage_min_rows),
        }
        diagnostics = compute_insurer_diagnostics(
            frame=frame,
            insurers=selected_insurers,
            thresholds=diagnostics_thresholds,
        )
        diagnostics_path = TABLES_DIR / f"{output_prefix}_insurer_diagnostics.csv"
        threshold_path = TABLES_DIR / f"{output_prefix}_insurer_diagnostic_thresholds.json"
        diagnostics.to_csv(diagnostics_path, index=False)
        threshold_path.write_text(json.dumps(diagnostics_thresholds, indent=2), encoding="utf-8")
        print(f"Wrote {diagnostics_path}")
        print(f"Wrote {threshold_path}")

    if args.run_transform_gates:
        print(
            f"  [transform-gates] Variants={selected_transform_variants}, "
            f"robust_tail_quantile={args.robust_tail_quantile}, robust_tail_weight={args.robust_tail_weight}",
            flush=True,
        )
        tg_fold_scores, tg_summary, tg_selection = evaluate_transform_gates(
            frame=frame,
            metadata=metadata,
            selected_insurers=selected_insurers,
            selected_fold_ids=selected_fold_ids,
            variants=selected_transform_variants,
            params=params,
            variant_id=variant_id,
            robust_tail_quantile=float(args.robust_tail_quantile),
            robust_tail_weight=float(args.robust_tail_weight),
            train_limit=args.train_limit,
            valid_limit=args.valid_limit,
        )
        tg_fold_path = TABLES_DIR / f"{output_prefix}_transform_gate_fold_scores.csv"
        tg_summary_path = TABLES_DIR / f"{output_prefix}_transform_gate_summary.csv"
        tg_selection_path = TABLES_DIR / f"{output_prefix}_transform_gate_selection.csv"
        tg_fold_scores.to_csv(tg_fold_path, index=False)
        tg_summary.to_csv(tg_summary_path, index=False)
        tg_selection.to_csv(tg_selection_path, index=False)
        transform_selection_df = tg_selection.copy()
        transform_selection_map = {
            row.insurer: row.selected_transform_variant for row in tg_selection.itertuples(index=False)
        }
        print(f"Wrote {tg_fold_path}")
        print(f"Wrote {tg_summary_path}")
        print(f"Wrote {tg_selection_path}")

    if args.run_segment_gates:
        print(
            f"  [segment-gates] min_train_rows={args.segment_min_train_rows} "
            f"max_pooled_mae_regression={args.segment_max_pooled_mae_regression}",
            flush=True,
        )
        sg_fold, sg_summary, sg_selection = evaluate_segment_gates(
            frame=frame,
            metadata=metadata,
            selected_insurers=selected_insurers,
            selected_fold_ids=selected_fold_ids,
            params=params,
            variant_id=variant_id,
            transform_selection=transform_selection_map,
            segment_min_train_rows=int(args.segment_min_train_rows),
            segment_max_pooled_mae_regression=float(args.segment_max_pooled_mae_regression),
            robust_tail_quantile=float(args.robust_tail_quantile),
            robust_tail_weight=float(args.robust_tail_weight),
            train_limit=args.train_limit,
            valid_limit=args.valid_limit,
        )
        sg_fold_path = TABLES_DIR / f"{output_prefix}_segment_gate_fold_scores.csv"
        sg_summary_path = TABLES_DIR / f"{output_prefix}_segment_gate_summary.csv"
        sg_selection_path = TABLES_DIR / f"{output_prefix}_segment_gate_selection.csv"
        sg_fold.to_csv(sg_fold_path, index=False)
        sg_summary.to_csv(sg_summary_path, index=False)
        sg_selection.to_csv(sg_selection_path, index=False)
        segment_selection_df = sg_selection.copy()
        segment_selection_map = {
            row.insurer: row.selected_segment_mode for row in sg_selection.itertuples(index=False)
        }
        print(f"Wrote {sg_fold_path}")
        print(f"Wrote {sg_summary_path}")
        print(f"Wrote {sg_selection_path}")

    if args.run_feature_selection:
        print(
            f"  [feature-selection] missing_threshold={args.feature_missing_threshold} "
            f"max_insurer_mae_regression={args.feature_max_insurer_mae_regression} "
            f"max_pooled_mae_regression={args.feature_max_pooled_mae_regression}",
            flush=True,
        )
        fs_ablation, fs_selection = evaluate_feature_selection(
            frame=frame,
            metadata=metadata,
            selected_insurers=selected_insurers,
            selected_fold_ids=selected_fold_ids,
            params=params,
            variant_id=variant_id,
            transform_selection=transform_selection_map,
            segment_selection=segment_selection_map,
            segment_min_train_rows=int(args.segment_min_train_rows),
            robust_tail_quantile=float(args.robust_tail_quantile),
            robust_tail_weight=float(args.robust_tail_weight),
            missing_threshold=float(args.feature_missing_threshold),
            max_insurer_mae_regression=float(args.feature_max_insurer_mae_regression),
            max_pooled_mae_regression=float(args.feature_max_pooled_mae_regression),
            train_limit=args.train_limit,
            valid_limit=args.valid_limit,
        )
        fs_ablation_path = TABLES_DIR / f"{output_prefix}_feature_family_ablation.csv"
        fs_selection_path = TABLES_DIR / f"{output_prefix}_feature_selection.csv"
        fs_ablation.to_csv(fs_ablation_path, index=False)
        fs_selection.to_csv(fs_selection_path, index=False)
        feature_selection_df = fs_selection.copy()
        for row in fs_selection.itertuples(index=False):
            cols = [c for c in str(row.selected_features).split(";") if c]
            selected_feature_map[row.insurer] = cols
        print(f"Wrote {fs_ablation_path}")
        print(f"Wrote {fs_selection_path}")

    if args.run_hyperparameter_tuning:
        print(
            f"  [hyperparameter-tuning] coarse={args.tuning_coarse_trials} "
            f"local={args.tuning_local_trials} stability={args.tuning_stability_seeds}",
            flush=True,
        )
        tuning_trials, tuning_best = run_hyperparameter_tuning(
            frame=frame,
            metadata=metadata,
            selected_insurers=selected_insurers,
            selected_fold_ids=selected_fold_ids,
            base_params=params,
            variant_id=variant_id,
            transform_selection=transform_selection_map,
            segment_selection=segment_selection_map,
            feature_selection=selected_feature_map,
            segment_min_train_rows=int(args.segment_min_train_rows),
            robust_tail_quantile=float(args.robust_tail_quantile),
            robust_tail_weight=float(args.robust_tail_weight),
            coarse_trials=int(args.tuning_coarse_trials),
            local_trials=int(args.tuning_local_trials),
            stability_seeds=int(args.tuning_stability_seeds),
            train_limit=args.train_limit,
            valid_limit=args.valid_limit,
        )
        tuning_trials_path = TABLES_DIR / f"{output_prefix}_tuning_trials.csv"
        tuning_best_path = TABLES_DIR / f"{output_prefix}_tuning_best.csv"
        tuning_trials.to_csv(tuning_trials_path, index=False)
        tuning_best.to_csv(tuning_best_path, index=False)
        tuned_best_df = tuning_best.copy()
        print(f"Wrote {tuning_trials_path}")
        print(f"Wrote {tuning_best_path}")

    fold_scores, oof_predictions, selected_frame = train_all_insurers(
        frame=frame,
        metadata=metadata,
        selected_insurers=selected_insurers,
        selected_fold_ids=selected_fold_ids,
        train_limit=args.train_limit,
        valid_limit=args.valid_limit,
        params=params,
        variant_id=variant_id,
        log_target=args.log_target,
        use_per_insurer_overrides=args.per_insurer_overrides,
        use_target_encoding=args.target_encoding,
        split_by_coverage=args.split_by_coverage,
    )

    summary = summarize_fold_scores(fold_scores)
    coverage = verify_oof_coverage(
        oof_predictions,
        selected_frame,
        expected_rows=int(fold_scores["n_scored_rows"].sum()),
    )

    fold_scores_path = TABLES_DIR / f"{output_prefix}_fold_scores.csv"
    summary_path = TABLES_DIR / f"{output_prefix}_summary.csv"
    oof_path = TABLES_DIR / f"{output_prefix}_oof_predictions.csv"
    coverage_path = TABLES_DIR / f"{output_prefix}_coverage_check.json"
    report_path = REPORTS_DIR / f"{output_prefix}.md"

    fold_scores.to_csv(fold_scores_path, index=False)
    summary.to_csv(summary_path, index=False)
    oof_predictions.to_csv(oof_path, index=False)
    coverage_path.write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    scope_lines = [
        f"- Split mode: `{args.split_mode}`",
        f"- Feature variant: `{variant_id or 'default'}`",
        f"- Params preset: `{args.params_preset or 'baseline'}`",
        f"- Insurers: `{', '.join(selected_insurers)}`",
        f"- Folds: `{', '.join(str(fold_id) for fold_id in selected_fold_ids)}`",
        f"- Train row cap per insurer-fold: `{args.train_limit}`",
        f"- Validation row cap per insurer-fold: `{args.valid_limit}`",
        f"- Output prefix: `{output_prefix}`",
        f"- Split by coverage: `{args.split_by_coverage}`",
        f"- Log target: `{args.log_target}`",
        f"- Target encoding: `{args.target_encoding}`",
        f"- Per-insurer overrides: `{args.per_insurer_overrides}`",
    ]
    if args.split_mode == "random_rows":
        scope_lines.append("- Warning: `random_rows` ignores profile-group leakage and is for diagnostics only.")
    write_baseline_markdown(
        summary,
        coverage,
        params,
        report_path,
        run_label=f"CatBoost ({variant_id or 'baseline'})",
        scope_lines=scope_lines,
        validation_label=(
            "grouped 5-fold CV from `reports/tables/block1_grouped_cv_folds.csv`"
            if args.split_mode == "grouped"
            else "deterministic 5-fold random row split for leakage diagnostics"
        ),
    )

    print(f"\nWrote {fold_scores_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {oof_path}")
    print(f"Wrote {coverage_path}")
    print(f"Wrote {report_path}")
    print(f"\n=== OVERALL POOLED MAE: {summary[summary['insurer']=='OVERALL']['mean_mae'].iloc[0]:.4f} ===")

    if args.run_promotion_controls and not tuned_best_df.empty:
        promotion_matrix = build_promotion_matrix(
            baseline_summary=summary,
            tuned_selection=tuned_best_df,
            transform_selection=transform_selection_df,
            segment_selection=segment_selection_df,
            feature_selection=feature_selection_df,
            max_insurer_regression=float(args.promotion_max_insurer_regression),
            max_pooled_regression=float(args.promotion_max_pooled_regression),
        )
        promotion_path = TABLES_DIR / f"{output_prefix}_promotion_matrix.csv"
        promotion_matrix.to_csv(promotion_path, index=False)

        config_pack = []
        for row in promotion_matrix.itertuples(index=False):
            config_pack.append(
                {
                    "insurer": row.insurer,
                    "promotion_pass": bool(row.promotion_pass),
                    "transform_variant": getattr(row, "selected_transform_variant", "raw"),
                    "segment_mode": getattr(row, "selected_segment_mode", "single"),
                    "n_features_final": int(getattr(row, "n_features_final", 0) or 0),
                    "selected_params_json": row.selected_params_json,
                    "insurer_regression": float(row.insurer_regression),
                }
            )
        config_pack_path = TABLES_DIR / f"{output_prefix}_production_config_pack.json"
        config_pack_path.write_text(json.dumps(config_pack, indent=2), encoding="utf-8")
        runbook_path = REPORTS_DIR / f"{output_prefix}_production_runbook.md"
        runbook_lines = [
            "# CatBoost Insurer Fine-Tuning Runbook",
            "",
            "## Promotion Gates",
            "",
            f"- Max insurer regression: `{args.promotion_max_insurer_regression}`",
            f"- Max pooled regression: `{args.promotion_max_pooled_regression}`",
            "",
            "## Required Artifacts",
            "",
            f"- Baseline summary: `{summary_path}`",
            f"- Transform gate selection: `{TABLES_DIR / f'{output_prefix}_transform_gate_selection.csv'}`",
            f"- Segment gate selection: `{TABLES_DIR / f'{output_prefix}_segment_gate_selection.csv'}`",
            f"- Feature selection: `{TABLES_DIR / f'{output_prefix}_feature_selection.csv'}`",
            f"- Tuning best: `{TABLES_DIR / f'{output_prefix}_tuning_best.csv'}`",
            f"- Promotion matrix: `{promotion_path}`",
            f"- Production config pack: `{config_pack_path}`",
            "",
            "## Deployment Checklist",
            "",
            "- Validate grouped-CV metrics and guardrails.",
            "- Freeze insurer manifests (feature set, transform, segment policy, params).",
            "- Train full-data models using the selected insurer settings.",
            "- Copy preprocessing policy and run metadata to model artifact directory.",
            "- Run block2/block3 inference smoke test and schema checks before release.",
        ]
        runbook_path.write_text("\n".join(runbook_lines) + "\n", encoding="utf-8")
        print(f"Wrote {promotion_path}")
        print(f"Wrote {config_pack_path}")
        print(f"Wrote {runbook_path}")


if __name__ == "__main__":
    main()
