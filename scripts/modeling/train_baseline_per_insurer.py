#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from baseline_pipeline import CatBoostConfig, VariantConfig, run_grouped_cv


ROOT_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "reports" / "modeling"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train insurer-by-insurer CatBoost baselines with grouped profile-hash CV."
    )
    parser.add_argument("--variant-name", default="baseline_default")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2-leaf-reg", type=float, default=5.0)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--progress-step-pct", type=int, default=5)

    parser.add_argument("--include-derived", action="store_true")
    parser.add_argument("--include-sparse-review-columns", action="store_true")
    parser.add_argument("--include-insurer-deductible", action="store_true")
    parser.add_argument("--aggregate-duplicate-profiles", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variant = VariantConfig(
        name=args.variant_name,
        include_derived=args.include_derived,
        include_sparse_review_columns=args.include_sparse_review_columns,
        include_insurer_deductible=args.include_insurer_deductible,
        aggregate_duplicate_profiles=args.aggregate_duplicate_profiles,
    )
    model_cfg = CatBoostConfig(
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=args.l2_leaf_reg,
        random_seed=args.random_seed,
    )
    artifact_paths = run_grouped_cv(
        variant=variant,
        catboost_cfg=model_cfg,
        n_splits=args.n_splits,
        output_dir=REPORT_DIR,
        max_rows=args.max_rows,
        progress_step_pct=args.progress_step_pct,
    )
    print("Generated artifacts:", flush=True)
    for label, path in artifact_paths.items():
        print(f"- {label}: {path}", flush=True)


if __name__ == "__main__":
    main()
