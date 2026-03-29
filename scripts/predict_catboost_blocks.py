#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

try:
    from eda_block1_common import ensure_output_dirs
    from feature_engineering import add_all_engineered_features
    from train_baseline_utils import (
        DEFAULT_SUBMISSIONS_DIR,
        artifact_dir_for_prefix,
        load_locked_block,
        load_model_bundle,
        predict_frame_with_model,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import ensure_output_dirs
    from scripts.feature_engineering import add_all_engineered_features
    from scripts.train_baseline_utils import (
        DEFAULT_SUBMISSIONS_DIR,
        artifact_dir_for_prefix,
        load_locked_block,
        load_model_bundle,
        predict_frame_with_model,
    )


INSURERS = list("ABCDEFGHIJK")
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


def _predict_with_transform(
    model: CatBoostRegressor,
    frame: pd.DataFrame,
    feature_columns: list[str],
    transform_variant: str,
) -> np.ndarray:
    pred = predict_frame_with_model(model, frame, feature_columns).to_numpy()
    if transform_variant == "log1p":
        pred = np.expm1(pred)
        pred = np.clip(pred, 0, None)
    return pred


def _load_optional_model(path: str | None) -> CatBoostRegressor | None:
    if not path:
        return None
    model = CatBoostRegressor()
    model.load_model(path)
    return model


def _predict_insurer_block(
    insurer: str,
    frame: pd.DataFrame,
    artifact_dir: Path,
) -> np.ndarray:
    model, bundle_metadata = load_model_bundle(artifact_dir, insurer)
    segment_mode = bundle_metadata.get("segment_mode", "single")
    transform_variant = bundle_metadata.get("transform_variant", "raw")
    feature_columns = bundle_metadata["feature_columns"]
    global_pred = _predict_with_transform(model, frame, feature_columns, transform_variant)

    if segment_mode == "single":
        return global_pred

    coverage_models = bundle_metadata.get("coverage_models", {}) or {}
    coverage_feature_columns = bundle_metadata.get("coverage_feature_columns", [c for c in feature_columns if c != "coverage"])
    if "coverage" not in frame.columns:
        return global_pred

    out = global_pred.copy()
    for cov, model_path in coverage_models.items():
        cov_model = _load_optional_model(model_path)
        if cov_model is None:
            continue
        mask = frame["coverage"].to_numpy() == cov
        if not mask.any():
            continue
        cov_frame = frame.loc[mask].copy()
        cov_pred = _predict_with_transform(
            cov_model,
            cov_frame,
            coverage_feature_columns,
            transform_variant,
        )
        out[mask] = cov_pred
    return out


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
    if run_metadata_path.exists():
        run_meta = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        needs_fe = run_meta.get("uses_engineered", False)

    summary_rows: list[dict] = []
    for block_name in blocks:
        frame, _, _, resolved_policy_path = load_locked_block(block_name, policy_path=policy_path)
        if needs_fe:
            print(f"Applying feature engineering to {block_name}...", flush=True)
            frame = add_all_engineered_features(frame)
            frame = frame.copy()
        predictions = pd.DataFrame({"quote_id": frame["quote_id"].to_numpy()})
        for insurer in INSURERS:
            predictions[f"Insurer_{insurer}_price"] = _predict_insurer_block(
                insurer=insurer,
                frame=frame,
                artifact_dir=artifact_dir,
            )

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
