#!/usr/bin/env python3
"""
Feature-engineering ablation study.

For each feature group (and various combinations) trains CatBoost per-insurer
models on a few folds and reports the pooled MAE.  This identifies which groups
help, hurt, or are redundant.

Usage examples:
    # Quick probe — 1 fold, 2 insurers, capped rows
    python scripts/run_fe_ablation.py --folds 0 --insurers A,B --train-limit 100000

    # Full ablation — all folds, all insurers
    python scripts/run_fe_ablation.py

    # With tuned params
    python scripts/run_fe_ablation.py --params-preset tuned --iterations 500
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from feature_engineering import FEATURE_GROUPS, add_all_engineered_features, apply_feature_groups
    from train_baseline_utils import (
        ALL_DEDUCTIBLE_COLUMNS,
        BASELINE_PARAMS,
        NAMED_PARAM_PRESETS,
        baseline_feature_columns,
        build_fold_score_row,
        insurer_target_column,
        load_training_frame_with_folds,
        summarize_fold_scores,
        train_single_fold_model,
        unique_preserving_order,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.feature_engineering import FEATURE_GROUPS, add_all_engineered_features, apply_feature_groups
    from scripts.train_baseline_utils import (
        ALL_DEDUCTIBLE_COLUMNS,
        BASELINE_PARAMS,
        NAMED_PARAM_PRESETS,
        baseline_feature_columns,
        build_fold_score_row,
        insurer_target_column,
        load_training_frame_with_folds,
        summarize_fold_scores,
        train_single_fold_model,
        unique_preserving_order,
    )


INSURERS = list("ABCDEFGHIJK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Feature engineering ablation study.")
    parser.add_argument("--insurers", default=",".join(INSURERS))
    parser.add_argument("--folds", default="all")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--valid-limit", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--params-preset", default=None, choices=list(NAMED_PARAM_PRESETS.keys()))
    parser.add_argument("--output-prefix", default="fe_ablation")
    return parser.parse_args()


def parse_insurers(raw: str) -> list[str]:
    return [v.strip().upper() for v in raw.split(",") if v.strip()]


def parse_folds(raw: str, available: list[int]) -> list[int]:
    if raw.strip().lower() == "all":
        return available
    return sorted({int(v.strip()) for v in raw.split(",") if v.strip()})


def build_feature_columns_for_ablation(
    metadata: dict,
    insurer: str,
    frame: pd.DataFrame,
    include_all_deductibles: bool = False,
    fe_columns: list[str] | None = None,
) -> list[str]:
    """Build feature columns: base + optional all-deductibles + optional fe columns."""
    base = baseline_feature_columns(metadata, insurer, variant_id="raw_derived_deductible_with_sparse")
    cols = list(base)
    if include_all_deductibles:
        for dc in ALL_DEDUCTIBLE_COLUMNS:
            if dc in frame.columns:
                cols.append(dc)
    if fe_columns:
        cols.extend(fe_columns)
    return unique_preserving_order(cols)


def run_variant(
    label: str,
    frame: pd.DataFrame,
    metadata: dict,
    insurers: list[str],
    fold_ids: list[int],
    feature_columns_fn,
    params: dict,
    train_limit: int | None,
    valid_limit: int | None,
) -> dict:
    """Train and evaluate a single ablation variant."""
    t0 = time.time()
    fold_score_rows: list[dict] = []

    for insurer in insurers:
        target_column = insurer_target_column(insurer)
        feature_columns = feature_columns_fn(insurer)
        required = ["quote_id", "fold_id", target_column] + [
            c for c in feature_columns if c in frame.columns
        ]
        insurer_frame = frame.loc[
            frame[target_column].notna(),
            list(dict.fromkeys(required)),
        ].copy()

        for fold_id in fold_ids:
            train_frame = insurer_frame.loc[insurer_frame["fold_id"] != fold_id]
            valid_frame = insurer_frame.loc[insurer_frame["fold_id"] == fold_id]
            if train_limit:
                train_frame = train_frame.head(train_limit).copy()
            if valid_limit:
                valid_frame = valid_frame.head(valid_limit).copy()

            _, predictions, _ = train_single_fold_model(
                train_frame=train_frame,
                valid_frame=valid_frame,
                feature_columns=feature_columns,
                target_column=target_column,
                params=params,
            )
            fold_score_rows.append(
                build_fold_score_row(insurer, int(fold_id), valid_frame, target_column, predictions)
            )

    summary = summarize_fold_scores(pd.DataFrame(fold_score_rows))
    overall = summary[summary["insurer"] == "OVERALL"].iloc[0]
    elapsed = time.time() - t0
    return {
        "variant": label,
        "pooled_mae": float(overall["mean_mae"]),
        "n_features": len(feature_columns_fn(insurers[0])),
        "elapsed_seconds": round(elapsed, 1),
    }


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    insurers = parse_insurers(args.insurers)

    if args.params_preset:
        params = dict(NAMED_PARAM_PRESETS[args.params_preset])
    else:
        params = dict(BASELINE_PARAMS)
    if args.iterations:
        params["iterations"] = args.iterations

    print("Loading data + folds...", flush=True)
    raw_frame, metadata, _ = load_training_frame_with_folds()
    fold_ids = parse_folds(args.folds, sorted(raw_frame["fold_id"].unique()))

    print("Applying ALL feature engineering groups...", flush=True)
    full_frame = add_all_engineered_features(raw_frame.copy()).copy()

    group_names = list(FEATURE_GROUPS.keys())
    fe_cols_by_group: dict[str, list[str]] = {}
    for gname in group_names:
        before = set(raw_frame.columns)
        enriched = apply_feature_groups(raw_frame.head(5).copy(), include=[gname])
        fe_cols_by_group[gname] = [c for c in enriched.columns if c not in before]
    all_fe_cols = [c for c in full_frame.columns if c.startswith("fe_")]

    results: list[dict] = []

    # --- Variant 0: baseline (no FE, own deductible only) ---
    print("\n[0] baseline (no FE)...", flush=True)
    results.append(run_variant(
        "baseline",
        raw_frame, metadata, insurers, fold_ids,
        lambda ins: baseline_feature_columns(metadata, ins, "raw_derived_deductible_with_sparse"),
        params, args.train_limit, args.valid_limit,
    ))
    print(f"    MAE = {results[-1]['pooled_mae']:.4f} ({results[-1]['n_features']} features)")

    # --- Variant 1: baseline + all 11 deductibles ---
    print("\n[1] baseline + all_deductibles...", flush=True)
    results.append(run_variant(
        "all_deductibles_only",
        raw_frame, metadata, insurers, fold_ids,
        lambda ins: build_feature_columns_for_ablation(metadata, ins, raw_frame, include_all_deductibles=True),
        params, args.train_limit, args.valid_limit,
    ))
    print(f"    MAE = {results[-1]['pooled_mae']:.4f} ({results[-1]['n_features']} features)")

    # --- Per-group ablation: baseline + single group ---
    for i, gname in enumerate(group_names):
        print(f"\n[{i+2}] baseline + {gname}...", flush=True)
        gcols = fe_cols_by_group[gname]
        results.append(run_variant(
            f"group_{gname}",
            full_frame, metadata, insurers, fold_ids,
            lambda ins, gc=gcols: build_feature_columns_for_ablation(metadata, ins, full_frame, fe_columns=gc),
            params, args.train_limit, args.valid_limit,
        ))
        print(f"    MAE = {results[-1]['pooled_mae']:.4f} ({results[-1]['n_features']} features)")

    # --- All FE groups (no extra deductibles) ---
    n = len(group_names) + 2
    print(f"\n[{n}] all_fe_groups...", flush=True)
    results.append(run_variant(
        "all_fe_groups",
        full_frame, metadata, insurers, fold_ids,
        lambda ins: build_feature_columns_for_ablation(metadata, ins, full_frame, fe_columns=all_fe_cols),
        params, args.train_limit, args.valid_limit,
    ))
    print(f"    MAE = {results[-1]['pooled_mae']:.4f} ({results[-1]['n_features']} features)")

    # --- All FE + all deductibles (the full stack) ---
    print(f"\n[{n+1}] full_stack (all FE + all deductibles)...", flush=True)
    results.append(run_variant(
        "full_stack",
        full_frame, metadata, insurers, fold_ids,
        lambda ins: build_feature_columns_for_ablation(
            metadata, ins, full_frame, include_all_deductibles=True, fe_columns=all_fe_cols
        ),
        params, args.train_limit, args.valid_limit,
    ))
    print(f"    MAE = {results[-1]['pooled_mae']:.4f} ({results[-1]['n_features']} features)")

    # --- Summary ---
    results_df = pd.DataFrame(results).sort_values("pooled_mae")
    baseline_mae = results[0]["pooled_mae"]
    results_df["delta_vs_baseline"] = results_df["pooled_mae"] - baseline_mae

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING ABLATION RESULTS")
    print("=" * 70)
    print(results_df.to_string(index=False))

    out_path = TABLES_DIR / f"{args.output_prefix}_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")

    report_lines = [
        "# Feature Engineering Ablation",
        "",
        f"- Params: `{json.dumps(params, sort_keys=True)}`",
        f"- Insurers: `{', '.join(insurers)}`",
        f"- Folds: `{', '.join(str(f) for f in fold_ids)}`",
        f"- Train limit: `{args.train_limit}`",
        "",
        "## Results (sorted by MAE)",
        "",
        "| Variant | Pooled MAE | Delta | Features | Time (s) |",
        "| ------- | ---------- | ----- | -------- | -------- |",
    ]
    for row in results_df.itertuples(index=False):
        report_lines.append(
            f"| `{row.variant}` | {row.pooled_mae:.4f} | {row.delta_vs_baseline:+.4f} | {row.n_features} | {row.elapsed_seconds:.0f} |"
        )
    report_path = REPORTS_DIR / f"{args.output_prefix}.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
