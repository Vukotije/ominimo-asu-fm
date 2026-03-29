#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from feature_engineering import (
        COVERAGE_TYPES,
        DEFAULT_TARGET_ENCODING_COLUMNS,
        FREQUENCY_ENCODING_COLUMNS,
        add_all_engineered_features,
        add_frequency_encoding_from_train,
        add_target_encoding,
        apply_geo_compression_state,
        compute_geo_compression_state,
        strip_coverage_interaction_features,
        te_columns_for_insurer,
        te_smoothing_for_insurer,
    )
    from train_baseline_utils import (
        BASELINE_PARAMS,
        MIN_COVERAGE_SPLIT_ROWS,
        NAMED_PARAM_PRESETS,
        PER_INSURER_OVERRIDES,
        available_feature_variants,
        baseline_feature_columns,
        build_fold_score_row,
        build_oof_rows,
        compute_bias_correction_factors,
        feature_variant_spec,
        insurer_target_column,
        load_training_frame_with_folds,
        log_target_for_insurer,
        summarize_fold_scores,
        train_single_fold_model,
        verify_oof_coverage,
        write_baseline_markdown,
    )
    from validation_utils import DEFAULT_RANDOM_SEED
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.feature_engineering import (
        COVERAGE_TYPES,
        DEFAULT_TARGET_ENCODING_COLUMNS,
        FREQUENCY_ENCODING_COLUMNS,
        add_all_engineered_features,
        add_frequency_encoding_from_train,
        add_target_encoding,
        apply_geo_compression_state,
        compute_geo_compression_state,
        strip_coverage_interaction_features,
        te_columns_for_insurer,
        te_smoothing_for_insurer,
    )
    from scripts.train_baseline_utils import (
        BASELINE_PARAMS,
        MIN_COVERAGE_SPLIT_ROWS,
        NAMED_PARAM_PRESETS,
        PER_INSURER_OVERRIDES,
        available_feature_variants,
        baseline_feature_columns,
        build_fold_score_row,
        build_oof_rows,
        compute_bias_correction_factors,
        feature_variant_spec,
        insurer_target_column,
        load_training_frame_with_folds,
        log_target_for_insurer,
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
        help="Apply per-fold target encoding (vehicle_model, vehicle_maker, municipality, postal_code).",
    )
    parser.add_argument(
        "--train-freq-from-train",
        action="store_true",
        default=False,
        help="Compute fe_*_freq from the training fold only (omit global frequency_encoding when loading FE).",
    )
    parser.add_argument(
        "--split-by-coverage",
        action="store_true",
        default=False,
        help="Train a separate model per coverage type (mtpl, limited_casco, casco) per insurer.",
    )
    parser.add_argument(
        "--te-smoothing",
        type=float,
        default=20.0,
        help="Target encoding smoothing (only with --target-encoding). Default 20.",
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
    insurer: str,
    te_smoothing: float = 20.0,
) -> tuple[pd.DataFrame, np.ndarray, int | None]:
    """Train a single fold (or fold×coverage slice); return valid_frame, predictions, CatBoost best_iteration."""
    fold_feature_columns = list(feature_columns)
    if use_target_encoding:
        train_frame, valid_frame = add_target_encoding(
            train_frame,
            valid_frame,
            target_column,
            columns=te_columns,
            smoothing=te_smoothing,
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

    model, predictions, _ = train_single_fold_model(
        train_frame=train_frame,
        valid_frame=valid_frame,
        feature_columns=fold_feature_columns,
        target_column=target_column,
        params=insurer_params,
        log_target=log_target,
        insurer=insurer,
    )

    if log_target:
        valid_frame = valid_frame.copy()
        valid_frame[target_column] = actual_targets

    bi = model.get_best_iteration()
    best_iter = int(bi) if bi is not None else None
    return valid_frame, predictions, best_iter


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
    use_target_encoding: bool = False,
    split_by_coverage: bool = False,
    use_train_freq_from_train: bool = False,
    te_smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    params = {**BASELINE_PARAMS, **(params or {})}
    validation_scope_frame = frame.loc[frame["fold_id"].isin(selected_fold_ids)].copy()

    fold_score_rows: list[dict] = []
    oof_frames: list[pd.DataFrame] = []

    for insurer in selected_insurers:
        insurer_params = {**params}
        if insurer in PER_INSURER_OVERRIDES:
            print(f"  [override] insurer={insurer}: {PER_INSURER_OVERRIDES[insurer]}", flush=True)

        effective_log_target = log_target_for_insurer(insurer, log_target)

        target_column = insurer_target_column(insurer)
        deductible_column = f"Insurer_{insurer}_deductible"
        fc_kwargs: dict = {"metadata": metadata, "insurer": insurer}
        if variant_id is not None:
            fc_kwargs["variant_id"] = variant_id
        fc_kwargs["frame"] = frame
        feature_columns = baseline_feature_columns(**fc_kwargs)
        if use_train_freq_from_train:
            freq_fe = [f"fe_{c}_freq" for c in FREQUENCY_ENCODING_COLUMNS]
            feature_columns = feature_columns + [c for c in freq_fe if c not in feature_columns]
        required = ["quote_id", "fold_id", target_column] + [
            c for c in feature_columns if c in frame.columns
        ]
        if split_by_coverage and "coverage" not in required:
            required.append("coverage")
        insurer_frame = frame.loc[
            frame[target_column].notna(),
            list(dict.fromkeys(required)),
        ].copy()

        te_columns = list(te_columns_for_insurer(insurer))

        for fold_id in selected_fold_ids:
            train_full = insurer_frame.loc[insurer_frame["fold_id"] != fold_id]
            valid_full = insurer_frame.loc[insurer_frame["fold_id"] == fold_id]

            if split_by_coverage:
                if use_train_freq_from_train:
                    train_full, valid_full = add_frequency_encoding_from_train(train_full, valid_full)
                cov_feat_split = strip_coverage_interaction_features(
                    [c for c in feature_columns if c != "coverage"]
                )
                insurer_te_smoothing = te_smoothing_for_insurer(insurer, te_smoothing)

                fold_valid_parts = []
                fold_pred_parts = []
                fold_best_iters: list[int] = []
                for cov in COVERAGE_TYPES:
                    train_cov = train_full.loc[train_full["coverage"] == cov]
                    valid_cov = valid_full.loc[valid_full["coverage"] == cov]
                    if len(train_cov) == 0 or len(valid_cov) == 0:
                        continue

                    if len(train_cov) < MIN_COVERAGE_SPLIT_ROWS:
                        use_train = train_full
                        use_feat = list(feature_columns)
                        cov_label = f"cov={cov} (combined-fallback, {len(train_cov)} rows)"
                    else:
                        use_train = train_cov
                        use_feat = cov_feat_split
                        cov_label = f"cov={cov}"

                    if train_limit is not None:
                        use_train = use_train.head(train_limit).copy()
                    if valid_limit is not None:
                        valid_cov = valid_cov.head(valid_limit).copy()

                    vf, preds, bi = _train_one_fold(
                        use_train, valid_cov, use_feat, target_column,
                        insurer_params, te_columns, use_target_encoding, effective_log_target,
                        label=f"insurer={insurer} fold={fold_id} {cov_label}",
                        insurer=insurer,
                        te_smoothing=insurer_te_smoothing,
                    )
                    fold_valid_parts.append(vf)
                    fold_pred_parts.append(preds)
                    if bi is not None:
                        fold_best_iters.append(bi)

                if not fold_valid_parts:
                    continue
                valid_frame = pd.concat(fold_valid_parts, ignore_index=True)
                predictions = np.concatenate(fold_pred_parts)
                agg_best_iter = int(np.median(fold_best_iters)) if fold_best_iters else None
            else:
                if train_limit is not None:
                    train_full = train_full.head(train_limit).copy()
                if valid_limit is not None:
                    valid_full = valid_full.head(valid_limit).copy()

                if use_train_freq_from_train:
                    train_full, valid_full = add_frequency_encoding_from_train(train_full, valid_full)

                insurer_te_smoothing = te_smoothing_for_insurer(insurer, te_smoothing)
                valid_frame, predictions, agg_best_iter = _train_one_fold(
                    train_full, valid_full, feature_columns, target_column,
                    insurer_params, te_columns, use_target_encoding, effective_log_target,
                    label=f"insurer={insurer} fold={fold_id}",
                    insurer=insurer,
                    te_smoothing=insurer_te_smoothing,
                )

            fold_score_rows.append(
                build_fold_score_row(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_frame,
                    target_column=target_column,
                    predictions=predictions,
                    best_iteration=agg_best_iter,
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
        fe_exclude = ["geo_compression"]
        if args.train_freq_from_train:
            fe_exclude.append("frequency_encoding")
        geo_state = compute_geo_compression_state(frame)
        frame = add_all_engineered_features(frame, exclude_groups=fe_exclude)
        frame = apply_geo_compression_state(frame, geo_state)
        frame = frame.copy()

    if args.split_mode == "random_rows":
        frame = frame.copy()
        frame["fold_id"] = build_random_row_fold_assignments(frame, n_folds=5)
    all_fold_ids = sorted(frame["fold_id"].unique())
    selected_insurers = parse_insurers(args.insurers)
    selected_fold_ids = parse_fold_ids(args.folds, all_fold_ids)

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
        print(
            "  [target-encoding] Per-fold TE (default columns "
            f"{list(DEFAULT_TARGET_ENCODING_COLUMNS)}; per-insurer overrides in "
            "feature_engineering.PER_INSURER_TE_COLUMNS).",
            flush=True,
        )
        print(f"  [te-smoothing] smoothing={args.te_smoothing}", flush=True)
    if args.train_freq_from_train:
        print("  [train-freq-from-train] Frequency encoding from training fold only.", flush=True)
    if PER_INSURER_OVERRIDES:
        print(f"  [per-insurer-overrides] Active for: {list(PER_INSURER_OVERRIDES.keys())}", flush=True)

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
        use_target_encoding=args.target_encoding,
        split_by_coverage=args.split_by_coverage,
        use_train_freq_from_train=args.train_freq_from_train,
        te_smoothing=args.te_smoothing,
    )

    log_target_insurers = {ins for ins in selected_insurers if log_target_for_insurer(ins, args.log_target)}
    bias_factors = compute_bias_correction_factors(oof_predictions, log_target_insurers)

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
    bias_path = TABLES_DIR / f"{output_prefix}_bias_correction_factors.json"
    bias_path.write_text(json.dumps(bias_factors, indent=2), encoding="utf-8")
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
        f"- Train freq from train fold: `{args.train_freq_from_train}`",
        f"- Per-insurer overrides: `{list(PER_INSURER_OVERRIDES.keys()) if PER_INSURER_OVERRIDES else 'none'}`",
        f"- TE smoothing: `{args.te_smoothing}`",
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
    print(f"Wrote {bias_path}")
    if any(abs(v - 1.0) > 0.001 for v in bias_factors.values()):
        print(f"Bias correction factors (log-target Jensen): {bias_factors}")
    print(f"Wrote {report_path}")
    print(f"\n=== OVERALL POOLED MAE: {summary[summary['insurer']=='OVERALL']['mean_mae'].iloc[0]:.4f} ===")


if __name__ == "__main__":
    main()
