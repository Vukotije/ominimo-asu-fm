#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from feature_engineering import (
        COVERAGE_TYPES,
        add_all_engineered_features,
        apply_frequency_encoding_state,
        apply_geo_compression_state,
        apply_target_encoding_state,
        compute_frequency_encoding_state,
        compute_geo_compression_state,
        compute_target_encoding_state,
        strip_coverage_interaction_features,
        te_columns_for_insurer,
        te_smoothing_for_insurer,
    )
    from train_baseline_utils import (
        BASELINE_PARAMS,
        MIN_COVERAGE_SPLIT_ROWS,
        NAMED_PARAM_PRESETS,
        artifact_dir_for_prefix,
        baseline_feature_columns,
        build_training_pool,
        feature_variant_spec,
        insurer_target_column,
        load_final_training_frame,
        log_target_for_insurer,
        params_for_insurer,
        save_model_bundle,
        train_catboost_on_frame,
        train_full_insurer_model,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.feature_engineering import (
        COVERAGE_TYPES,
        add_all_engineered_features,
        apply_frequency_encoding_state,
        apply_geo_compression_state,
        apply_target_encoding_state,
        compute_frequency_encoding_state,
        compute_geo_compression_state,
        compute_target_encoding_state,
        strip_coverage_interaction_features,
        te_columns_for_insurer,
        te_smoothing_for_insurer,
    )
    from scripts.train_baseline_utils import (
        BASELINE_PARAMS,
        MIN_COVERAGE_SPLIT_ROWS,
        NAMED_PARAM_PRESETS,
        artifact_dir_for_prefix,
        baseline_feature_columns,
        build_training_pool,
        feature_variant_spec,
        insurer_target_column,
        load_final_training_frame,
        log_target_for_insurer,
        params_for_insurer,
        save_model_bundle,
        train_catboost_on_frame,
        train_full_insurer_model,
    )


INSURERS = list("ABCDEFGHIJK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final CatBoost models on full block1.")
    parser.add_argument("--insurers", default=",".join(INSURERS), help="Comma-separated insurers, e.g. A,B,C")
    parser.add_argument("--iterations", type=int, default=None, help="Optional CatBoost iterations override.")
    parser.add_argument("--train-limit", type=int, default=None, help="Optional cap per insurer (or per slice if split-by-coverage).")
    parser.add_argument("--output-prefix", default="catboost_final", help="Prefix for artifacts and reports.")
    parser.add_argument("--artifact-dir", default=None, help="Optional explicit artifact directory.")
    parser.add_argument("--policy-path", default=None, help="Optional preprocessing policy CSV path.")
    parser.add_argument("--feature-variant", default=None, help="Feature variant id.")
    parser.add_argument("--params-preset", default=None, choices=list(NAMED_PARAM_PRESETS.keys()), help="Named parameter preset.")
    parser.add_argument(
        "--split-by-coverage",
        action="store_true",
        help="Train one model per insurer × coverage (mtpl, limited_casco, casco); drop coverage from features.",
    )
    parser.add_argument(
        "--target-encoding",
        action="store_true",
        help="Smoothed target encoding on full training slice; state saved in bundle JSON for inference.",
    )
    parser.add_argument(
        "--log-target",
        action="store_true",
        help="Train on log1p(price); inference must use same flag in predict script.",
    )
    parser.add_argument(
        "--early-stopping-fold",
        type=int,
        default=None,
        help="Fold id to use as holdout for early stopping (requires block1_grouped_cv_folds.csv); refit on all rows with best iteration.",
    )
    parser.add_argument(
        "--te-smoothing",
        type=float,
        default=20.0,
        help="Smoothing for target encoding (only with --target-encoding).",
    )
    parser.add_argument(
        "--train-freq-from-train",
        action="store_true",
        help="Frequency fe_*_freq from full Block 1 only (matches CV --train-freq-from-train); saved for predict.",
    )
    parser.add_argument(
        "--bias-correction-file",
        default=None,
        help="JSON with per-insurer bias correction factors from CV OOF (saved by train_catboost_baselines.py).",
    )
    return parser.parse_args()


def parse_insurers(raw_value: str) -> list[str]:
    insurers = [value.strip().upper() for value in raw_value.split(",") if value.strip()]
    invalid = [value for value in insurers if value not in INSURERS]
    if invalid:
        raise ValueError(f"Unknown insurers: {invalid}")
    return insurers


def write_training_markdown(
    summary: pd.DataFrame,
    output_path: Path,
    artifact_dir: Path,
    params: dict,
    policy_path: Path,
    output_prefix: str,
) -> None:
    lines = [
        "# CatBoost Final Models",
        "",
        "## Setup",
        "",
        f"- Output prefix: `{output_prefix}`",
        f"- Artifact directory: `{artifact_dir}`",
        f"- Policy path: `{policy_path}`",
        f"- Parameters: `{json.dumps(params, sort_keys=True)}`",
        "",
        "## Training Summary",
        "",
    ]
    for row in summary.sort_values("insurer").itertuples(index=False):
        cov = getattr(row, "coverage", "") or ""
        cov_part = f", coverage `{cov}`" if cov else ""
        lines.append(
            f"- Insurer `{row.insurer}`{cov_part}: `{row.n_training_rows}` rows, `{row.n_feature_columns}` features, "
            f"`{row.n_categorical_features}` categorical features"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _feature_columns_for_insurer(
    metadata: dict,
    insurer: str,
    variant_id: str,
    frame: pd.DataFrame,
    drop_coverage: bool,
) -> list[str]:
    fc = baseline_feature_columns(metadata, insurer, variant_id=variant_id, frame=frame)
    if drop_coverage:
        fc = [c for c in fc if c != "coverage"]
    return fc


def _feature_columns_plus_te(base_columns: list[str], te_state: dict | None) -> list[str]:
    """Match CV: append fe_<col>_te for each column in persisted TE state (train_catboost_baselines._train_one_fold)."""
    if not te_state:
        return list(base_columns)
    extra = [f"fe_{c}_te" for c in te_state.get("columns", [])]
    return list(base_columns) + extra


def _train_slice_final(
    work: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    params: dict,
    log_target: bool,
    use_te: bool,
    te_smoothing: float,
    te_columns: list[str],
    early_stopping_fold: int | None,
) -> tuple[object, dict, dict | None, list[str]]:
    """
    Returns (model, training_info, target_encoding_state_full or None, model_feature_columns).
    When use_te, model_feature_columns includes fe_*_te (CatBoost pool columns); same list must go in bundle JSON for predict.
    """
    te_cols = [c for c in te_columns if c in work.columns]
    hold = early_stopping_fold is not None and "fold_id" in work.columns

    if use_te and hold:
        tr_raw = work.loc[work["fold_id"] != early_stopping_fold]
        ho_raw = work.loc[work["fold_id"] == early_stopping_fold]
        if len(tr_raw) == 0 or len(ho_raw) == 0:
            hold = False

    if use_te:
        st_full = compute_target_encoding_state(work, target_column, te_cols, te_smoothing)
        full_enc = apply_target_encoding_state(work, st_full)
        model_fc = _feature_columns_plus_te(feature_columns, st_full)
        if hold:
            st_tr = compute_target_encoding_state(tr_raw, target_column, te_cols, te_smoothing)
            tr_enc = apply_target_encoding_state(tr_raw, st_tr)
            ho_enc = apply_target_encoding_state(ho_raw, st_tr)
            model_fc_hold = _feature_columns_plus_te(feature_columns, st_tr)
            _, fit_info = train_catboost_on_frame(
                tr_enc,
                model_fc_hold,
                target_column,
                params=params,
                log_target=log_target,
                eval_frame=ho_enc,
                refit_with_best_iteration=False,
            )
            refit_it = int(fit_info.get("refit_iterations") or params.get("iterations", 500))
            p_final = {**BASELINE_PARAMS, **params}
            p_final = dict(p_final)
            p_final.pop("early_stopping_rounds", None)
            p_final["iterations"] = min(refit_it, int(p_final.get("iterations", 9999)))
            model, fit_final = train_catboost_on_frame(
                full_enc,
                model_fc,
                target_column,
                params=p_final,
                log_target=log_target,
                eval_frame=None,
                refit_with_best_iteration=False,
            )
            training_info = {
                "best_iteration_held_out": fit_info.get("best_iteration"),
                "refit_iterations": p_final["iterations"],
                **fit_final,
            }
        else:
            model, fit_final = train_catboost_on_frame(
                full_enc,
                model_fc,
                target_column,
                params=params,
                log_target=log_target,
                eval_frame=None,
                refit_with_best_iteration=False,
            )
            training_info = dict(fit_final)
        return model, training_info, st_full, model_fc

    if hold:
        tr_raw = work.loc[work["fold_id"] != early_stopping_fold]
        ho_raw = work.loc[work["fold_id"] == early_stopping_fold]
        _, fit_info = train_catboost_on_frame(
            tr_raw,
            feature_columns,
            target_column,
            params=params,
            log_target=log_target,
            eval_frame=ho_raw,
            refit_with_best_iteration=False,
        )
        refit_it = int(fit_info.get("refit_iterations") or params.get("iterations", 500))
        p_final = {**BASELINE_PARAMS, **params}
        p_final = dict(p_final)
        p_final.pop("early_stopping_rounds", None)
        p_final["iterations"] = min(refit_it, int(p_final.get("iterations", 9999)))
        model, fit_final = train_catboost_on_frame(
            work,
            feature_columns,
            target_column,
            params=p_final,
            log_target=log_target,
            eval_frame=None,
            refit_with_best_iteration=False,
        )
        training_info = {
            "best_iteration_held_out": fit_info.get("best_iteration"),
            "refit_iterations": p_final["iterations"],
            **fit_final,
        }
        return model, training_info, None, list(feature_columns)

    model, fit_final = train_catboost_on_frame(
        work,
        feature_columns,
        target_column,
        params=params,
        log_target=log_target,
        eval_frame=None,
        refit_with_best_iteration=False,
    )
    return model, dict(fit_final), None, list(feature_columns)


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    selected_insurers = parse_insurers(args.insurers)
    if args.params_preset:
        params = dict(NAMED_PARAM_PRESETS[args.params_preset])
    else:
        params = dict(BASELINE_PARAMS)
    if args.iterations is not None:
        params["iterations"] = args.iterations

    artifact_dir = Path(args.artifact_dir) if args.artifact_dir else artifact_dir_for_prefix(args.output_prefix)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    variant_id = args.feature_variant
    needs_fe = variant_id is not None and feature_variant_spec(variant_id).get("uses_engineered")
    resolved_variant = variant_id or "raw_derived_deductible_with_sparse"

    frame, metadata, policy, policy_path = load_final_training_frame(
        policy_path=Path(args.policy_path) if args.policy_path else None
    )
    freq_state_path = artifact_dir / "frequency_encoding_state.json"
    geo_state_path = artifact_dir / "geo_compression_state.json"
    if needs_fe:
        print(f"Applying feature engineering for variant={variant_id}...", flush=True)
        geo_state = compute_geo_compression_state(frame)
        geo_state_path.write_text(json.dumps(geo_state), encoding="utf-8")
        exclude = ["frequency_encoding", "geo_compression"]
        if args.train_freq_from_train:
            freq_state = compute_frequency_encoding_state(frame)
            frame = add_all_engineered_features(frame, exclude_groups=exclude)
            frame = apply_frequency_encoding_state(frame, freq_state)
            freq_state_path.write_text(json.dumps(freq_state), encoding="utf-8")
        else:
            exclude = ["geo_compression"]
            frame = add_all_engineered_features(frame, exclude_groups=exclude)
            if freq_state_path.exists():
                freq_state_path.unlink()
        frame = apply_geo_compression_state(frame, geo_state)
        frame = frame.copy()

    if args.early_stopping_fold is not None:
        fold_path = TABLES_DIR / "block1_grouped_cv_folds.csv"
        if not fold_path.exists():
            raise FileNotFoundError(f"--early-stopping-fold requires {fold_path}")
        folds = pd.read_csv(fold_path, usecols=["quote_id", "fold_id"])
        frame = frame.merge(folds, on="quote_id", how="left")
        print(f"Merged fold_id; using fold {args.early_stopping_fold} as holdout for early stopping.", flush=True)

    artifact_policy_path = artifact_dir / "preprocessing_column_policy.csv"
    policy.to_csv(artifact_policy_path, index=False)

    bias_corrections: dict[str, float] = {}
    if args.bias_correction_file:
        bc_path = Path(args.bias_correction_file)
        if bc_path.exists():
            bias_corrections = json.loads(bc_path.read_text(encoding="utf-8"))
            print(f"Loaded bias correction factors: {bias_corrections}", flush=True)

    summary_rows: list[dict] = []

    if args.split_by_coverage:
        for insurer in selected_insurers:
            te_columns = list(te_columns_for_insurer(insurer))
            insurer_params = params_for_insurer(params, insurer)
            effective_log_target = log_target_for_insurer(insurer, args.log_target)
            target_column = insurer_target_column(insurer)
            insurer_te_smoothing = te_smoothing_for_insurer(insurer, args.te_smoothing)
            bias_factor = bias_corrections.get(insurer, 1.0)
            for coverage in COVERAGE_TYPES:
                mask = frame[target_column].notna() & (frame["coverage"] == coverage)
                slice_row_count = int(mask.sum())
                if slice_row_count == 0:
                    print(f"Skip insurer={insurer} coverage={coverage} (no rows)", flush=True)
                    continue

                if slice_row_count < MIN_COVERAGE_SPLIT_ROWS:
                    print(
                        f"  [fallback] insurer={insurer} coverage={coverage} "
                        f"only {slice_row_count} rows < {MIN_COVERAGE_SPLIT_ROWS}; using combined model",
                        flush=True,
                    )
                    work = frame.loc[frame[target_column].notna()].copy()
                    feature_columns = _feature_columns_for_insurer(
                        metadata, insurer, resolved_variant, frame, drop_coverage=False
                    )
                else:
                    work = frame.loc[mask].copy()
                    feature_columns = strip_coverage_interaction_features(
                        _feature_columns_for_insurer(
                            metadata, insurer, resolved_variant, frame, drop_coverage=True
                        )
                    )

                if args.train_limit is not None:
                    work = work.head(args.train_limit).copy()

                print(
                    f"Training insurer={insurer} coverage={coverage} rows={len(work)} features={len(feature_columns)}",
                    flush=True,
                )
                model, fit_extra, te_state, model_fc = _train_slice_final(
                    work,
                    feature_columns,
                    target_column,
                    insurer_params,
                    effective_log_target,
                    args.target_encoding,
                    insurer_te_smoothing,
                    te_columns,
                    args.early_stopping_fold,
                )
                work_pool = (
                    apply_target_encoding_state(work.copy(), te_state) if te_state is not None else work
                )
                _, cat_features = build_training_pool(work_pool, model_fc, target_column)

                bundle_metadata = {
                    "insurer": insurer,
                    "coverage": coverage,
                    "split_by_coverage": True,
                    "model_family": "CatBoostRegressor",
                    "output_prefix": args.output_prefix,
                    "block_name": "block1",
                    "target_column": target_column,
                    "deductible_column": f"Insurer_{insurer}_deductible",
                    "feature_columns": model_fc,
                    "params": insurer_params,
                    "policy_source_path": str(policy_path),
                    "artifact_policy_path": str(artifact_policy_path),
                    "reference_date": metadata["reference_date"],
                    "normalized_yes_no_columns": metadata["normalized_yes_no_columns"],
                    "date_columns": metadata["date_columns"],
                    "n_training_rows": int(len(work)),
                    "n_feature_columns": int(len(model_fc)),
                    "n_categorical_features": int(len(cat_features)),
                    "log_target": effective_log_target,
                    "target_encoding_state": te_state,
                    "uses_target_encoding": bool(te_state),
                    "bias_correction_factor": bias_factor,
                    **{k: v for k, v in fit_extra.items() if k not in ("log_target", "refit")},
                }
                artifact_paths = save_model_bundle(
                    model, artifact_dir, insurer, bundle_metadata, coverage=coverage
                )
                summary_rows.append(
                    {
                        "insurer": insurer,
                        "coverage": coverage,
                        "target_column": target_column,
                        "n_training_rows": int(len(work)),
                        "n_feature_columns": int(len(model_fc)),
                        "n_categorical_features": int(len(cat_features)),
                        "model_path": artifact_paths["model_path"],
                        "metadata_path": artifact_paths["metadata_path"],
                    }
                )
    else:
        for insurer in selected_insurers:
            te_columns = list(te_columns_for_insurer(insurer))
            insurer_params = params_for_insurer(params, insurer)
            effective_log_target = log_target_for_insurer(insurer, args.log_target)
            target_column = insurer_target_column(insurer)
            insurer_te_smoothing = te_smoothing_for_insurer(insurer, args.te_smoothing)
            bias_factor = bias_corrections.get(insurer, 1.0)
            deductible_column = f"Insurer_{insurer}_deductible"
            feature_columns = _feature_columns_for_insurer(
                metadata, insurer, resolved_variant, frame, drop_coverage=False
            )
            work = frame.loc[frame[target_column].notna()].copy()
            if args.train_limit is not None:
                work = work.head(args.train_limit).copy()

            if args.target_encoding or (args.early_stopping_fold is not None and "fold_id" in frame.columns):
                print(
                    f"Training final model insurer={insurer} rows={len(work)} "
                    f"(target_encoding={args.target_encoding}, early_stop_fold={args.early_stopping_fold})",
                    flush=True,
                )
                model, fit_extra, te_state, model_fc = _train_slice_final(
                    work,
                    feature_columns,
                    target_column,
                    insurer_params,
                    effective_log_target,
                    args.target_encoding,
                    insurer_te_smoothing,
                    te_columns,
                    args.early_stopping_fold,
                )
                work_pool = (
                    apply_target_encoding_state(work.copy(), te_state) if te_state is not None else work
                )
                _, cat_features = build_training_pool(work_pool, model_fc, target_column)
                bundle_metadata = {
                    "insurer": insurer,
                    "coverage": None,
                    "split_by_coverage": False,
                    "model_family": "CatBoostRegressor",
                    "output_prefix": args.output_prefix,
                    "block_name": "block1",
                    "target_column": target_column,
                    "deductible_column": deductible_column,
                    "feature_columns": model_fc,
                    "params": insurer_params,
                    "policy_source_path": str(policy_path),
                    "artifact_policy_path": str(artifact_policy_path),
                    "reference_date": metadata["reference_date"],
                    "normalized_yes_no_columns": metadata["normalized_yes_no_columns"],
                    "date_columns": metadata["date_columns"],
                    "n_training_rows": int(len(work)),
                    "n_feature_columns": int(len(model_fc)),
                    "n_categorical_features": int(len(cat_features)),
                    "log_target": effective_log_target,
                    "target_encoding_state": te_state,
                    "uses_target_encoding": bool(te_state),
                    "bias_correction_factor": bias_factor,
                    **{k: v for k, v in fit_extra.items() if k not in ("log_target", "refit")},
                }
            else:
                print(f"Training final model insurer={insurer}", flush=True)
                model, spec, training_info = train_full_insurer_model(
                    frame=frame,
                    metadata=metadata,
                    insurer=insurer,
                    params=params,
                    train_limit=args.train_limit,
                    variant_id=resolved_variant,
                    log_target=effective_log_target,
                    eval_frame=None,
                    refit_with_best_iteration=True,
                    drop_coverage_from_features=False,
                )
                bundle_metadata = {
                    "insurer": insurer,
                    "coverage": None,
                    "split_by_coverage": False,
                    "model_family": "CatBoostRegressor",
                    "output_prefix": args.output_prefix,
                    "block_name": "block1",
                    "target_column": spec["target_column"],
                    "deductible_column": spec["deductible_column"],
                    "feature_columns": spec["feature_columns"],
                    "params": insurer_params,
                    "policy_source_path": str(policy_path),
                    "artifact_policy_path": str(artifact_policy_path),
                    "reference_date": metadata["reference_date"],
                    "normalized_yes_no_columns": metadata["normalized_yes_no_columns"],
                    "date_columns": metadata["date_columns"],
                    **training_info,
                    "log_target": effective_log_target,
                    "target_encoding_state": None,
                    "uses_target_encoding": False,
                    "bias_correction_factor": bias_factor,
                }
            artifact_paths = save_model_bundle(model, artifact_dir, insurer, bundle_metadata)
            summary_rows.append(
                {
                    "insurer": insurer,
                    "coverage": "",
                    "target_column": bundle_metadata["target_column"],
                    "n_training_rows": bundle_metadata["n_training_rows"],
                    "n_feature_columns": bundle_metadata["n_feature_columns"],
                    "n_categorical_features": bundle_metadata["n_categorical_features"],
                    "model_path": artifact_paths["model_path"],
                    "metadata_path": artifact_paths["metadata_path"],
                }
            )

    run_metadata = {
        "output_prefix": args.output_prefix,
        "artifact_dir": str(artifact_dir),
        "policy_source_path": str(policy_path),
        "artifact_policy_path": str(artifact_policy_path),
        "feature_variant": variant_id,
        "uses_engineered": needs_fe,
        "insurers": selected_insurers,
        "params": params,
        "train_limit": args.train_limit,
        "block1_row_count": metadata["row_count"],
        "split_by_coverage": args.split_by_coverage,
        "target_encoding": args.target_encoding,
        "log_target": args.log_target,
        "early_stopping_fold": args.early_stopping_fold,
        "te_smoothing": args.te_smoothing,
        "train_freq_from_train": bool(args.train_freq_from_train and needs_fe),
        "frequency_encoding_state_file": "frequency_encoding_state.json"
        if (args.train_freq_from_train and needs_fe)
        else None,
        "geo_compression_state_file": "geo_compression_state.json" if needs_fe else None,
    }
    run_metadata_path = artifact_dir / "run_metadata.json"
    run_metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print(
        "Parity reminder: "
        f"feature_variant={variant_id!r} split_by_coverage={args.split_by_coverage} "
        f"target_encoding={args.target_encoding} log_target={args.log_target} "
        f"train_freq_from_train={bool(args.train_freq_from_train and needs_fe)} "
        f"early_stopping_fold={args.early_stopping_fold!r} te_smoothing={args.te_smoothing}",
        flush=True,
    )

    summary = pd.DataFrame(summary_rows).sort_values(["insurer", "coverage"])
    summary_path = TABLES_DIR / f"{args.output_prefix}_training_summary.csv"
    report_path = REPORTS_DIR / f"{args.output_prefix}_models.md"
    summary.to_csv(summary_path, index=False)
    write_training_markdown(summary, report_path, artifact_dir, params, artifact_policy_path, args.output_prefix)

    print(f"Wrote {artifact_policy_path}")
    print(f"Wrote {run_metadata_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
