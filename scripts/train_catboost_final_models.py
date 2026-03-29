#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from feature_engineering import add_all_engineered_features
    from train_baseline_utils import (
        BASELINE_PARAMS,
        NAMED_PARAM_PRESETS,
        artifact_dir_for_prefix,
        baseline_feature_columns,
        build_training_pool,
        feature_variant_spec,
        load_final_training_frame,
        insurer_target_column,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.feature_engineering import add_all_engineered_features
    from scripts.train_baseline_utils import (
        BASELINE_PARAMS,
        NAMED_PARAM_PRESETS,
        artifact_dir_for_prefix,
        baseline_feature_columns,
        build_training_pool,
        feature_variant_spec,
        load_final_training_frame,
        insurer_target_column,
    )


INSURERS = list("ABCDEFGHIJK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final CatBoost models on full block1.")
    parser.add_argument("--insurers", default=",".join(INSURERS), help="Comma-separated insurers, e.g. A,B,C")
    parser.add_argument("--iterations", type=int, default=None, help="Optional CatBoost iterations override.")
    parser.add_argument("--train-limit", type=int, default=None, help="Optional cap per insurer for smoke tests.")
    parser.add_argument("--output-prefix", default="catboost_final", help="Prefix for artifacts and reports.")
    parser.add_argument("--artifact-dir", default=None, help="Optional explicit artifact directory.")
    parser.add_argument("--policy-path", default=None, help="Optional preprocessing policy CSV path.")
    parser.add_argument("--feature-variant", default=None, help="Feature variant id.")
    parser.add_argument("--params-preset", default=None, choices=list(NAMED_PARAM_PRESETS.keys()), help="Named parameter preset.")
    parser.add_argument(
        "--use-production-config",
        action="store_true",
        default=False,
        help="Use insurer-specific config artifacts from CV tuning outputs.",
    )
    parser.add_argument(
        "--tuning-prefix",
        default=None,
        help="Prefix used by train_catboost_baselines artifacts (defaults to output-prefix).",
    )
    parser.add_argument(
        "--promotion-matrix-path",
        default=None,
        help="Optional explicit path to <prefix>_promotion_matrix.csv.",
    )
    parser.add_argument(
        "--segment-min-train-rows",
        type=int,
        default=1000,
        help="Minimum rows per coverage segment for split/hybrid final training.",
    )
    parser.add_argument(
        "--robust-tail-quantile",
        type=float,
        default=0.95,
        help="Upper-tail quantile used for robust_tail weighting in final training.",
    )
    parser.add_argument(
        "--robust-tail-weight",
        type=float,
        default=2.5,
        help="Sample weight used for robust_tail weighting in final training.",
    )
    return parser.parse_args()


def parse_insurers(raw_value: str) -> list[str]:
    insurers = [value.strip().upper() for value in raw_value.split(",") if value.strip()]
    invalid = [value for value in insurers if value not in INSURERS]
    if invalid:
        raise ValueError(f"Unknown insurers: {invalid}")
    return insurers


def _build_tail_weights(y: pd.Series, q: float, weight: float) -> np.ndarray:
    threshold = float(y.quantile(q))
    return np.where(y.to_numpy() >= threshold, float(weight), 1.0)


def _train_single_final_model(
    train_frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    params: dict,
    transform_variant: str,
    robust_tail_quantile: float,
    robust_tail_weight: float,
) -> tuple[CatBoostRegressor, int]:
    log_target = transform_variant == "log1p"
    robust_tail = transform_variant == "robust_tail"
    model_frame = train_frame.copy()
    train_weights = None
    if robust_tail:
        train_weights = _build_tail_weights(
            model_frame[target_column],
            q=robust_tail_quantile,
            weight=robust_tail_weight,
        )
    if log_target:
        model_frame[target_column] = np.log1p(model_frame[target_column])

    train_pool, _ = build_training_pool(
        model_frame,
        feature_columns,
        target_column,
        train_weights=train_weights,
    )
    model = CatBoostRegressor(**params)
    model.fit(train_pool)
    return model, int(len(model_frame))


def _read_promotion_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "insurer" not in df.columns:
        raise ValueError(f"Invalid promotion matrix (missing insurer): {path}")
    return df


def _parse_feature_list(raw_value: str | float) -> list[str]:
    if not isinstance(raw_value, str) or not raw_value.strip():
        return []
    return [x for x in raw_value.split(";") if x]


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
        lines.append(
            f"- Insurer `{row.insurer}`: `{row.n_training_rows}` rows, `{row.n_feature_columns}` features, "
            f"`{row.n_categorical_features}` categorical features"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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

    frame, metadata, policy, policy_path = load_final_training_frame(
        policy_path=Path(args.policy_path) if args.policy_path else None
    )
    if needs_fe:
        print(f"Applying feature engineering for variant={variant_id}...", flush=True)
        frame = add_all_engineered_features(frame)
        frame = frame.copy()

    artifact_policy_path = artifact_dir / "preprocessing_column_policy.csv"
    policy.to_csv(artifact_policy_path, index=False)

    insurer_config: dict[str, dict] = {}
    if args.use_production_config:
        tuning_prefix = args.tuning_prefix or args.output_prefix
        promotion_matrix_path = (
            Path(args.promotion_matrix_path)
            if args.promotion_matrix_path
            else (TABLES_DIR / f"{tuning_prefix}_promotion_matrix.csv")
        )
        promotion_df = _read_promotion_matrix(promotion_matrix_path)
        for row in promotion_df.itertuples(index=False):
            insurer_config[row.insurer] = {
                "segment_mode": getattr(row, "selected_segment_mode", "single"),
                "transform_variant": getattr(row, "selected_transform_variant", "raw"),
                "selected_features": _parse_feature_list(getattr(row, "selected_features", "")),
                "selected_params_json": getattr(row, "selected_params_json", ""),
            }
        print(f"Loaded production config from {promotion_matrix_path}", flush=True)

    summary_rows: list[dict] = []
    for insurer in selected_insurers:
        print(f"Training final model insurer={insurer}", flush=True)
        cfg = insurer_config.get(insurer, {})
        transform_variant = cfg.get("transform_variant", "raw")
        segment_mode = cfg.get("segment_mode", "single")
        selected_features = cfg.get("selected_features", [])
        insurer_params = dict(params)
        params_json = cfg.get("selected_params_json", "")
        if isinstance(params_json, str) and params_json.strip():
            try:
                insurer_params.update(json.loads(params_json))
            except json.JSONDecodeError:
                pass

        target_column = insurer_target_column(insurer)
        if selected_features:
            feature_columns = [c for c in selected_features if c in frame.columns]
        else:
            feature_columns = baseline_feature_columns(
                metadata=metadata,
                insurer=insurer,
                variant_id=variant_id or "raw_derived_deductible_with_sparse",
                frame=frame,
            )

        training_frame = frame.loc[frame[target_column].notna(), ["quote_id", "coverage", target_column] + feature_columns].copy()
        if args.train_limit is not None:
            training_frame = training_frame.head(args.train_limit).copy()

        coverage_models: dict[str, str] = {}
        coverage_feature_columns = [c for c in feature_columns if c != "coverage"]
        if segment_mode in {"split", "hybrid"}:
            for cov in ["mtpl", "limited_casco", "casco"]:
                cov_frame = training_frame.loc[training_frame["coverage"] == cov, ["quote_id", target_column] + coverage_feature_columns].copy()
                if len(cov_frame) < args.segment_min_train_rows:
                    continue
                cov_model, _ = _train_single_final_model(
                    train_frame=cov_frame,
                    feature_columns=coverage_feature_columns,
                    target_column=target_column,
                    params=insurer_params,
                    transform_variant=transform_variant,
                    robust_tail_quantile=float(args.robust_tail_quantile),
                    robust_tail_weight=float(args.robust_tail_weight),
                )
                cov_model_path = artifact_dir / f"insurer_{insurer}_cov_{cov}.cbm"
                cov_model.save_model(str(cov_model_path))
                coverage_models[cov] = str(cov_model_path)

        # Always train a global fallback model.
        global_frame = training_frame[["quote_id", target_column] + feature_columns].copy()
        global_model, n_training_rows = _train_single_final_model(
            train_frame=global_frame,
            feature_columns=feature_columns,
            target_column=target_column,
            params=insurer_params,
            transform_variant=transform_variant,
            robust_tail_quantile=float(args.robust_tail_quantile),
            robust_tail_weight=float(args.robust_tail_weight),
        )
        model_path = artifact_dir / f"insurer_{insurer}.cbm"
        metadata_path = artifact_dir / f"insurer_{insurer}.json"
        global_model.save_model(str(model_path))
        bundle_metadata = {
            "insurer": insurer,
            "model_family": "CatBoostRegressor",
            "output_prefix": args.output_prefix,
            "block_name": "block1",
            "target_column": target_column,
            "feature_columns": feature_columns,
            "params": insurer_params,
            "segment_mode": segment_mode,
            "transform_variant": transform_variant,
            "coverage_models": coverage_models,
            "coverage_feature_columns": coverage_feature_columns,
            "policy_source_path": str(policy_path),
            "artifact_policy_path": str(artifact_policy_path),
            "reference_date": metadata["reference_date"],
            "normalized_yes_no_columns": metadata["normalized_yes_no_columns"],
            "date_columns": metadata["date_columns"],
            "n_training_rows": int(n_training_rows),
            "n_feature_columns": int(len(feature_columns)),
            "n_categorical_features": None,
        }
        metadata_path.write_text(json.dumps(bundle_metadata, indent=2), encoding="utf-8")
        summary_rows.append(
            {
                "insurer": insurer,
                "target_column": target_column,
                "deductible_column": f"Insurer_{insurer}_deductible",
                "n_training_rows": int(n_training_rows),
                "n_feature_columns": int(len(feature_columns)),
                "n_categorical_features": None,
                "model_path": str(model_path),
                "metadata_path": str(metadata_path),
                "segment_mode": segment_mode,
                "transform_variant": transform_variant,
                "n_coverage_models": int(len(coverage_models)),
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
    }
    run_metadata_path = artifact_dir / "run_metadata.json"
    run_metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    summary = pd.DataFrame(summary_rows).sort_values("insurer")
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
