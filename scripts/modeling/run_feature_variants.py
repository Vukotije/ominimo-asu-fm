#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from baseline_pipeline import CatBoostConfig, default_variants, run_grouped_cv


ROOT_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "reports" / "modeling"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled grouped-CV feature variants for insurer baseline models."
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2-leaf-reg", type=float, default=5.0)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--progress-step-pct", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg = CatBoostConfig(
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        l2_leaf_reg=args.l2_leaf_reg,
        random_seed=args.random_seed,
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    result_rows: list[dict] = []
    for variant in default_variants():
        print(f"Running variant: {variant.name}")
        paths = run_grouped_cv(
            variant=variant,
            catboost_cfg=model_cfg,
            n_splits=args.n_splits,
            output_dir=REPORT_DIR,
            max_rows=args.max_rows,
            progress_step_pct=args.progress_step_pct,
        )
        insurer_df = pd.read_csv(paths["insurer_mae"])
        pooled_mae = pd.read_csv(paths["oof_predictions"])["abs_error"].mean()
        result_rows.append(
            {
                "variant": variant.name,
                "pooled_mae": float(pooled_mae),
                "mean_insurer_mae": float(insurer_df["mae"].mean()),
                "max_insurer_mae": float(insurer_df["mae"].max()),
            }
        )

    comparison_df = pd.DataFrame(result_rows).sort_values("pooled_mae")
    comparison_path = REPORT_DIR / "variant_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    summary_path = REPORT_DIR / "variant_comparison.md"
    lines = ["# Feature Variant Comparison", ""]
    for _, row in comparison_df.iterrows():
        lines.append(
            f"- `{row['variant']}`: pooled MAE `{row['pooled_mae']:.4f}`, "
            f"mean insurer MAE `{row['mean_insurer_mae']:.4f}`, max insurer MAE `{row['max_insurer_mae']:.4f}`"
        )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {comparison_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
