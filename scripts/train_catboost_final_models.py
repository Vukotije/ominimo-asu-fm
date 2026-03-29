#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from feature_engineering import add_all_engineered_features
    from train_baseline_utils import (
        BASELINE_PARAMS,
        CURRENT_DEFAULT_VARIANT,
        NAMED_PARAM_PRESETS,
        artifact_dir_for_prefix,
        feature_variant_spec,
        load_final_training_frame,
        save_model_bundle,
        train_full_insurer_model,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.feature_engineering import add_all_engineered_features
    from scripts.train_baseline_utils import (
        BASELINE_PARAMS,
        CURRENT_DEFAULT_VARIANT,
        NAMED_PARAM_PRESETS,
        artifact_dir_for_prefix,
        feature_variant_spec,
        load_final_training_frame,
        save_model_bundle,
        train_full_insurer_model,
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

    variant_id = args.feature_variant or CURRENT_DEFAULT_VARIANT
    needs_fe = feature_variant_spec(variant_id).get("uses_engineered")

    frame, metadata, policy, policy_path = load_final_training_frame(
        policy_path=Path(args.policy_path) if args.policy_path else None
    )
    if needs_fe:
        print(f"Applying feature engineering for variant={variant_id}...", flush=True)
        frame = add_all_engineered_features(frame)
        frame = frame.copy()

    artifact_policy_path = artifact_dir / "preprocessing_column_policy.csv"
    policy.to_csv(artifact_policy_path, index=False)

    summary_rows: list[dict] = []
    for insurer in selected_insurers:
        print(f"Training final model insurer={insurer}", flush=True)
        model, spec, training_info = train_full_insurer_model(
            frame=frame,
            metadata=metadata,
            insurer=insurer,
            params=params,
            train_limit=args.train_limit,
            variant_id=variant_id,
        )
        bundle_metadata = {
            "insurer": insurer,
            "model_family": "CatBoostRegressor",
            "output_prefix": args.output_prefix,
            "block_name": "block1",
            "target_column": spec["target_column"],
            "deductible_column": spec["deductible_column"],
            "feature_columns": spec["feature_columns"],
            "params": params,
            "policy_source_path": str(policy_path),
            "artifact_policy_path": str(artifact_policy_path),
            "reference_date": metadata["reference_date"],
            "normalized_yes_no_columns": metadata["normalized_yes_no_columns"],
            "date_columns": metadata["date_columns"],
            **training_info,
        }
        artifact_paths = save_model_bundle(model, artifact_dir, insurer, bundle_metadata)
        summary_rows.append(
            {
                "insurer": insurer,
                "target_column": spec["target_column"],
                "deductible_column": spec["deductible_column"],
                "n_training_rows": training_info["n_training_rows"],
                "n_feature_columns": training_info["n_feature_columns"],
                "n_categorical_features": training_info["n_categorical_features"],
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
