#!/usr/bin/env python3
"""Generate Block 2/Block 3 submission CSVs from saved CatBoost model bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from eda_block1_common import ensure_output_dirs
    from feature_engineering import (
        COVERAGE_TYPES,
        add_all_engineered_features,
        apply_frequency_encoding_state,
        apply_geo_compression_state,
        apply_target_encoding_state,
    )
    from train_baseline_utils import (
        DEFAULT_SUBMISSIONS_DIR,
        INSURERS,
        artifact_dir_for_prefix,
        load_locked_block,
        load_model_bundle,
        predict_frame_with_model,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import ensure_output_dirs
    from scripts.feature_engineering import (
        COVERAGE_TYPES,
        add_all_engineered_features,
        apply_frequency_encoding_state,
        apply_geo_compression_state,
        apply_target_encoding_state,
    )
    from scripts.train_baseline_utils import (
        DEFAULT_SUBMISSIONS_DIR,
        INSURERS,
        artifact_dir_for_prefix,
        load_locked_block,
        load_model_bundle,
        predict_frame_with_model,
    )
VALID_BLOCKS = {"block2", "block3"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict block2/block3 with saved CatBoost models.")
    parser.add_argument("--blocks", default="block2,block3", help="Comma-separated blocks: block2,block3")
    parser.add_argument("--output-prefix", default="catboost_final", help="Prefix used for model artifacts and submissions.")
    parser.add_argument("--artifact-dir", default=None, help="Optional explicit model artifact directory.")
    parser.add_argument("--output-dir", default=None, help="Optional explicit submissions directory.")
    parser.add_argument("--policy-path", default=None, help="Optional preprocessing policy CSV path.")
    return parser.parse_args()


def parse_blocks(raw_value: str) -> list[str]:
    blocks = [value.strip() for value in raw_value.split(",") if value.strip()]
    invalid = [value for value in blocks if value not in VALID_BLOCKS]
    if invalid:
        raise ValueError(f"Unknown blocks: {invalid}")
    return blocks


def submission_columns() -> list[str]:
    return ["quote_id", *[f"Insurer_{insurer}_price" for insurer in INSURERS]]


def default_policy_for_artifact_dir(artifact_dir: Path) -> Path | None:
    candidate = artifact_dir / "preprocessing_column_policy.csv"
    return candidate if candidate.exists() else None


def write_prediction_summary(summary_rows: list[dict], output_path: Path) -> None:
    lines = [
        "# CatBoost Block Predictions",
        "",
        "## Outputs",
        "",
    ]
    for row in summary_rows:
        lines.append(
            f"- `{row['block_name']}`: `{row['row_count']}` rows written to `{row['output_path']}` using policy `{row['policy_path']}`"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def predict_insurer_column_split_coverage(
    frame: pd.DataFrame,
    artifact_dir: Path,
    insurer: str,
    default_log_target: bool,
) -> np.ndarray:
    pred_col = np.full(len(frame), np.nan, dtype=np.float64)
    for cov in COVERAGE_TYPES:
        mask = frame["coverage"] == cov
        if not mask.any():
            continue
        meta_path = artifact_dir / f"insurer_{insurer}_{cov}.json"
        if not meta_path.exists():
            continue
        bundle_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        sub = frame.loc[mask].copy()
        te_state = bundle_metadata.get("target_encoding_state")
        if te_state:
            sub = apply_target_encoding_state(sub, te_state)
        model, _meta = load_model_bundle(artifact_dir, insurer, coverage=cov)
        feature_columns = bundle_metadata["feature_columns"]
        lt = bundle_metadata.get("log_target", default_log_target)
        preds = predict_frame_with_model(model, sub, feature_columns, log_target=lt).to_numpy()
        bias = bundle_metadata.get("bias_correction_factor", 1.0)
        if bias != 1.0:
            preds = preds * bias
        pred_col[mask.to_numpy()] = preds

    if np.isnan(pred_col).any():
        legacy_meta = artifact_dir / f"insurer_{insurer}.json"
        if legacy_meta.exists():
            bundle_metadata = json.loads(legacy_meta.read_text(encoding="utf-8"))
            sub = frame.copy()
            if bundle_metadata.get("target_encoding_state"):
                sub = apply_target_encoding_state(sub, bundle_metadata["target_encoding_state"])
            model, _ = load_model_bundle(artifact_dir, insurer)
            lt = bundle_metadata.get("log_target", default_log_target)
            fill = predict_frame_with_model(
                model, sub, bundle_metadata["feature_columns"], log_target=lt
            ).to_numpy()
            bias = bundle_metadata.get("bias_correction_factor", 1.0)
            if bias != 1.0:
                fill = fill * bias
            nan_m = np.isnan(pred_col)
            pred_col[nan_m] = fill[nan_m]

    return pred_col


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    blocks = parse_blocks(args.blocks)
    artifact_dir = Path(args.artifact_dir) if args.artifact_dir else artifact_dir_for_prefix(args.output_prefix)
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_SUBMISSIONS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    policy_path = Path(args.policy_path) if args.policy_path else default_policy_for_artifact_dir(artifact_dir)

    run_metadata_path = artifact_dir / "run_metadata.json"
    needs_fe = False
    split_by_coverage = False
    default_log_target = False
    freq_state: dict | None = None
    geo_state: dict | None = None
    if run_metadata_path.exists():
        run_meta = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        needs_fe = run_meta.get("uses_engineered", False)
        split_by_coverage = run_meta.get("split_by_coverage", False)
        default_log_target = run_meta.get("log_target", False)
        if needs_fe and run_meta.get("train_freq_from_train"):
            rel = run_meta.get("frequency_encoding_state_file") or "frequency_encoding_state.json"
            fp = artifact_dir / rel
            if fp.exists():
                freq_state = json.loads(fp.read_text(encoding="utf-8"))
            else:
                print(
                    f"Warning: train_freq_from_train in run_metadata but missing {fp}; using global frequency encoding.",
                    flush=True,
                )
        if needs_fe:
            rel_geo = run_meta.get("geo_compression_state_file") or "geo_compression_state.json"
            fp_geo = artifact_dir / rel_geo
            if fp_geo.exists():
                geo_state = json.loads(fp_geo.read_text(encoding="utf-8"))

    summary_rows: list[dict] = []
    for block_name in blocks:
        frame, _, _, resolved_policy_path = load_locked_block(block_name, policy_path=policy_path)
        if needs_fe:
            print(f"Applying feature engineering to {block_name}...", flush=True)
            exclude = []
            if freq_state is not None:
                exclude.append("frequency_encoding")
            if geo_state is not None:
                exclude.append("geo_compression")
            frame = add_all_engineered_features(frame, exclude_groups=exclude or None)
            if freq_state is not None:
                frame = apply_frequency_encoding_state(frame, freq_state)
            if geo_state is not None:
                frame = apply_geo_compression_state(frame, geo_state)
            frame = frame.copy()
        predictions = pd.DataFrame({"quote_id": frame["quote_id"].to_numpy()})
        for insurer in INSURERS:
            if split_by_coverage:
                predictions[f"Insurer_{insurer}_price"] = predict_insurer_column_split_coverage(
                    frame, artifact_dir, insurer, default_log_target
                )
            else:
                model, bundle_metadata = load_model_bundle(artifact_dir, insurer)
                sub = frame.copy()
                if bundle_metadata.get("target_encoding_state"):
                    sub = apply_target_encoding_state(sub, bundle_metadata["target_encoding_state"])
                feature_columns = bundle_metadata["feature_columns"]
                lt = bundle_metadata.get("log_target", default_log_target)
                preds = predict_frame_with_model(
                    model, sub, feature_columns, log_target=lt
                ).to_numpy()
                bias = bundle_metadata.get("bias_correction_factor", 1.0)
                if bias != 1.0:
                    preds = preds * bias
                predictions[f"Insurer_{insurer}_price"] = preds

        predictions = predictions[submission_columns()]
        output_path = output_dir / f"{block_name}_{args.output_prefix}.csv"
        predictions.to_csv(output_path, sep=";", index=False)
        summary_rows.append(
            {
                "block_name": block_name,
                "row_count": int(len(predictions)),
                "output_path": str(output_path),
                "policy_path": str(resolved_policy_path),
            }
        )
        print(f"Wrote {output_path}")

    summary_path = output_dir / f"{args.output_prefix}_prediction_summary.json"
    report_path = output_dir / f"{args.output_prefix}_prediction_summary.md"
    summary_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    write_prediction_summary(summary_rows, report_path)
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
