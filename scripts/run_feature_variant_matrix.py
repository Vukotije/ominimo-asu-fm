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
        aggregate_duplicate_profiles_for_training,
        available_feature_variants,
        baseline_feature_columns,
        build_fold_score_row,
        feature_variant_spec,
        insurer_target_column,
        load_training_frame_with_folds,
        raw_profile_feature_columns,
        train_single_fold_model,
    )
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.feature_engineering import add_all_engineered_features
    from scripts.train_baseline_utils import (
        BASELINE_PARAMS,
        CURRENT_DEFAULT_VARIANT,
        aggregate_duplicate_profiles_for_training,
        available_feature_variants,
        baseline_feature_columns,
        build_fold_score_row,
        feature_variant_spec,
        insurer_target_column,
        load_training_frame_with_folds,
        raw_profile_feature_columns,
        train_single_fold_model,
    )


INSURERS = list("ABCDEFGHIJK")
REFERENCE_VARIANT = "raw_only"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run grouped-CV feature variant experiments.")
    parser.add_argument("--variants", default="all", help="Comma-separated variant ids or 'all'.")
    parser.add_argument("--insurers", default=",".join(INSURERS), help="Comma-separated insurers, e.g. A,B,C")
    parser.add_argument("--folds", default="all", help="Comma-separated fold ids or 'all'")
    parser.add_argument("--train-limit", type=int, default=None, help="Optional max training rows per insurer-fold before aggregation.")
    parser.add_argument("--valid-limit", type=int, default=None, help="Optional max validation rows per insurer-fold.")
    parser.add_argument("--iterations", type=int, default=None, help="Optional CatBoost iterations override.")
    parser.add_argument("--output-prefix", default="feature_variant_matrix", help="Artifact prefix for reports/tables.")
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


def parse_variant_ids(raw_value: str) -> list[str]:
    all_variants = available_feature_variants()
    if raw_value.strip().lower() == "all":
        return all_variants
    variants = [value.strip() for value in raw_value.split(",") if value.strip()]
    invalid = [value for value in variants if value not in all_variants]
    if invalid:
        raise ValueError(f"Unknown feature variants: {invalid}")
    return variants


def unique_preserving_order(columns: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for column in columns:
        if column not in seen:
            seen.add(column)
            output.append(column)
    return output


def build_variant_summary(fold_scores: pd.DataFrame) -> pd.DataFrame:
    insurer_summary = (
        fold_scores.groupby(["variant_id", "insurer"])
        .agg(
            folds=("fold_id", "nunique"),
            total_scored_rows=("n_scored_rows", "sum"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            abs_error_sum=("pooled_contribution_abs_error_sum", "sum"),
        )
        .reset_index()
        .sort_values(["variant_id", "insurer"])
    )
    insurer_summary["pooled_mae"] = insurer_summary["abs_error_sum"] / insurer_summary["total_scored_rows"]

    overall_rows = []
    for variant_id, group in fold_scores.groupby("variant_id"):
        total_abs_error = float(group["pooled_contribution_abs_error_sum"].sum())
        total_scored_rows = int(group["n_scored_rows"].sum())
        overall_rows.append(
            {
                "variant_id": variant_id,
                "insurer": "OVERALL",
                "folds": int(group["fold_id"].nunique()),
                "total_scored_rows": total_scored_rows,
                "mean_mae": total_abs_error / total_scored_rows if total_scored_rows else float("nan"),
                "std_mae": float("nan"),
                "abs_error_sum": total_abs_error,
                "pooled_mae": total_abs_error / total_scored_rows if total_scored_rows else float("nan"),
            }
        )
    return pd.concat([insurer_summary, pd.DataFrame(overall_rows)], ignore_index=True)


def build_variant_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    overall = summary[summary["insurer"] == "OVERALL"].copy()
    reference_pooled = float(overall.loc[overall["variant_id"] == REFERENCE_VARIANT, "pooled_mae"].iloc[0])
    default_pooled = float(overall.loc[overall["variant_id"] == CURRENT_DEFAULT_VARIANT, "pooled_mae"].iloc[0])
    rows = []
    for row in overall.itertuples(index=False):
        spec = feature_variant_spec(row.variant_id)
        rows.append(
            {
                "variant_id": row.variant_id,
                "pooled_mae": row.pooled_mae,
                "total_scored_rows": row.total_scored_rows,
                "delta_vs_raw_only": row.pooled_mae - reference_pooled,
                "delta_vs_current_default": row.pooled_mae - default_pooled,
                "uses_deductible": spec["uses_deductible"],
                "uses_derived": spec["uses_derived"],
                "uses_sparse_columns": spec["uses_sparse_columns"],
                "uses_duplicate_aggregation": spec["uses_duplicate_aggregation"],
            }
        )
    return pd.DataFrame(rows).sort_values("pooled_mae").reset_index(drop=True)


def build_insurer_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    insurer_summary = summary[summary["insurer"] != "OVERALL"].copy()
    reference = insurer_summary.loc[insurer_summary["variant_id"] == REFERENCE_VARIANT, ["insurer", "pooled_mae"]].rename(
        columns={"pooled_mae": "raw_only_pooled_mae"}
    )
    default = insurer_summary.loc[
        insurer_summary["variant_id"] == CURRENT_DEFAULT_VARIANT,
        ["insurer", "pooled_mae"],
    ].rename(columns={"pooled_mae": "current_default_pooled_mae"})
    merged = insurer_summary.merge(reference, on="insurer", how="left").merge(default, on="insurer", how="left")
    merged["delta_vs_raw_only"] = merged["pooled_mae"] - merged["raw_only_pooled_mae"]
    merged["delta_vs_current_default"] = merged["pooled_mae"] - merged["current_default_pooled_mae"]
    return merged.sort_values(["variant_id", "insurer"]).reset_index(drop=True)


def build_verification_summary(
    fold_scores: pd.DataFrame,
    train_row_stats: pd.DataFrame,
) -> dict:
    variant_scored_rows = (
        fold_scores.groupby("variant_id")["n_scored_rows"].sum().sort_index().to_dict()
    )
    validation_rows = (
        train_row_stats.groupby("variant_id")["validation_rows"].sum().sort_index().to_dict()
    )
    equal_scored_rows = len(set(variant_scored_rows.values())) == 1
    equal_validation_rows = len(set(validation_rows.values())) == 1

    def aggregation_pair_stats(aggregated_variant: str, plain_variant: str) -> dict:
        agg = train_row_stats[train_row_stats["variant_id"] == aggregated_variant].copy()
        plain = train_row_stats[train_row_stats["variant_id"] == plain_variant].copy()
        merged = agg.merge(
            plain,
            on=["fold_id", "insurer"],
            suffixes=("_agg", "_plain"),
            how="inner",
        )
        return {
            "all_train_rows_non_increasing": bool(
                (merged["train_rows_after_aggregation_agg"] <= merged["train_rows_after_aggregation_plain"]).all()
            ),
            "any_train_rows_strictly_reduced": bool(
                (merged["train_rows_after_aggregation_agg"] < merged["train_rows_after_aggregation_plain"]).any()
            ),
            "validation_rows_match": bool((merged["validation_rows_agg"] == merged["validation_rows_plain"]).all()),
        }

    return {
        "variant_scored_rows": variant_scored_rows,
        "validation_rows_by_variant": validation_rows,
        "equal_scored_rows_across_variants": equal_scored_rows,
        "equal_validation_rows_across_variants": equal_validation_rows,
        "aggregation_checks": {
            "raw_derived_deductible_aggregated_vs_with_sparse": aggregation_pair_stats(
                "raw_derived_deductible_aggregated",
                "raw_derived_deductible_with_sparse",
            ),
            "raw_derived_deductible_no_sparse_aggregated_vs_no_sparse": aggregation_pair_stats(
                "raw_derived_deductible_no_sparse_aggregated",
                "raw_derived_deductible_no_sparse",
            ),
        },
    }


def write_variant_markdown(
    comparison: pd.DataFrame,
    insurer_deltas: pd.DataFrame,
    verification: dict,
    output_path: Path,
    params: dict,
    selected_variants: list[str],
) -> None:
    best = comparison.sort_values("pooled_mae").iloc[0]
    sparse_pair = comparison.set_index("variant_id")
    sparse_delta = float(
        sparse_pair.loc["raw_derived_deductible_no_sparse", "pooled_mae"]
        - sparse_pair.loc["raw_derived_deductible_with_sparse", "pooled_mae"]
    )
    agg_delta = float(
        sparse_pair.loc["raw_derived_deductible_aggregated", "pooled_mae"]
        - sparse_pair.loc["raw_derived_deductible_with_sparse", "pooled_mae"]
    )
    top_improvers = (
        insurer_deltas[insurer_deltas["variant_id"] == best["variant_id"]]
        .sort_values("delta_vs_current_default")
        .head(3)
    )

    lines = [
        "# Feature Variant Matrix",
        "",
        "## Setup",
        "",
        f"- Variants: `{', '.join(selected_variants)}`",
        f"- Parameters: `{json.dumps(params, sort_keys=True)}`",
        "",
        "## Best Overall Variant",
        "",
        f"- Best pooled MAE variant: `{best['variant_id']}` at `{best['pooled_mae']:.6f}`",
        f"- Delta vs `raw_only`: `{best['delta_vs_raw_only']:.6f}`",
        f"- Delta vs current default `{CURRENT_DEFAULT_VARIANT}`: `{best['delta_vs_current_default']:.6f}`",
        "",
        "## Controlled Comparisons",
        "",
        f"- Sparse columns effect (`no_sparse - with_sparse` pooled MAE): `{sparse_delta:.6f}`",
        f"- Duplicate aggregation effect (`aggregated - with_sparse` pooled MAE): `{agg_delta:.6f}`",
        "",
        "## Insurer Notes",
        "",
    ]
    for row in top_improvers.itertuples(index=False):
        lines.append(
            f"- Insurer `{row.insurer}` under `{row.variant_id}`: pooled MAE `{row.pooled_mae:.6f}`, "
            f"delta vs current default `{row.delta_vs_current_default:.6f}`"
        )
    lines.extend(
        [
            "",
            "## Verification",
            "",
            f"- Equal scored rows across variants: `{verification['equal_scored_rows_across_variants']}`",
            f"- Equal validation rows across variants: `{verification['equal_validation_rows_across_variants']}`",
            "- Aggregation checks were written to the verification JSON for pairwise inspection.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    selected_variants = parse_variant_ids(args.variants)
    selected_insurers = parse_insurers(args.insurers)
    frame, metadata, _ = load_training_frame_with_folds()
    selected_fold_ids = parse_fold_ids(args.folds, sorted(frame["fold_id"].unique()))
    params = dict(BASELINE_PARAMS)
    if args.iterations is not None:
        params["iterations"] = args.iterations

    fold_score_rows: list[dict] = []
    train_row_stats_rows: list[dict] = []
    raw_profile_columns = raw_profile_feature_columns(metadata)
    engineered_frame: pd.DataFrame | None = None

    if any(feature_variant_spec(variant_id).get("uses_engineered") for variant_id in selected_variants):
        # Materialize FE once so engineered variants discover the full fe_* column set.
        engineered_frame = add_all_engineered_features(frame.copy()).copy()

    for variant_id in selected_variants:
        variant_spec = feature_variant_spec(variant_id)
        variant_frame = engineered_frame if variant_spec.get("uses_engineered") else frame
        for insurer in selected_insurers:
            target_column = insurer_target_column(insurer)
            feature_columns = baseline_feature_columns(
                metadata,
                insurer,
                variant_id=variant_id,
                frame=variant_frame,
            )
            required_columns = unique_preserving_order(
                ["quote_id", "fold_id", target_column, *feature_columns, *raw_profile_columns]
            )
            insurer_frame = variant_frame.loc[variant_frame[target_column].notna(), required_columns].copy()

            for fold_id in selected_fold_ids:
                train_frame = insurer_frame.loc[insurer_frame["fold_id"] != fold_id].copy()
                valid_frame = insurer_frame.loc[insurer_frame["fold_id"] == fold_id].copy()
                if args.train_limit is not None:
                    train_frame = train_frame.head(args.train_limit).copy()
                if args.valid_limit is not None:
                    valid_frame = valid_frame.head(args.valid_limit).copy()

                train_model_frame = train_frame[["quote_id", target_column, *feature_columns]].copy()
                aggregation_stats = {
                    "train_rows_before_aggregation": int(len(train_model_frame)),
                    "train_rows_after_aggregation": int(len(train_model_frame)),
                    "rows_removed_by_aggregation": 0,
                }
                if variant_spec["uses_duplicate_aggregation"]:
                    train_model_frame, aggregation_stats = aggregate_duplicate_profiles_for_training(
                        training_frame=train_frame,
                        target_column=target_column,
                        feature_columns=feature_columns,
                        raw_profile_columns=raw_profile_columns,
                    )

                valid_model_frame = valid_frame[["quote_id", target_column, *feature_columns]].copy()
                print(
                    f"Variant={variant_id} insurer={insurer} fold={fold_id} "
                    f"train_rows={len(train_model_frame)} valid_rows={len(valid_model_frame)}",
                    flush=True,
                )
                _, predictions, _ = train_single_fold_model(
                    train_frame=train_model_frame,
                    valid_frame=valid_model_frame,
                    feature_columns=feature_columns,
                    target_column=target_column,
                    params=params,
                )
                fold_row = build_fold_score_row(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_model_frame,
                    target_column=target_column,
                    predictions=predictions,
                )
                fold_row["variant_id"] = variant_id
                fold_score_rows.append(fold_row)
                train_row_stats_rows.append(
                    {
                        "variant_id": variant_id,
                        "fold_id": int(fold_id),
                        "insurer": insurer,
                        "train_rows_before_aggregation": aggregation_stats["train_rows_before_aggregation"],
                        "train_rows_after_aggregation": aggregation_stats["train_rows_after_aggregation"],
                        "rows_removed_by_aggregation": aggregation_stats["rows_removed_by_aggregation"],
                        "validation_rows": int(len(valid_model_frame)),
                    }
                )

    fold_scores = pd.DataFrame(fold_score_rows)[
        ["variant_id", "fold_id", "insurer", "price_column", "n_scored_rows", "mae", "pooled_contribution_abs_error_sum"]
    ].sort_values(["variant_id", "fold_id", "insurer"]).reset_index(drop=True)
    train_row_stats = pd.DataFrame(train_row_stats_rows).sort_values(["variant_id", "fold_id", "insurer"]).reset_index(drop=True)
    summary = build_variant_summary(fold_scores)
    comparison = build_variant_comparison(summary)
    insurer_deltas = build_insurer_deltas(summary)
    verification = build_verification_summary(fold_scores, train_row_stats)

    fold_scores_path = TABLES_DIR / f"{args.output_prefix}_fold_scores.csv"
    summary_path = TABLES_DIR / f"{args.output_prefix}_summary.csv"
    comparison_path = TABLES_DIR / f"{args.output_prefix}_comparison.csv"
    insurer_deltas_path = TABLES_DIR / f"{args.output_prefix}_insurer_deltas.csv"
    train_row_stats_path = TABLES_DIR / f"{args.output_prefix}_train_row_counts.csv"
    verification_path = TABLES_DIR / f"{args.output_prefix}_verification.json"
    report_path = REPORTS_DIR / f"{args.output_prefix}.md"

    fold_scores.to_csv(fold_scores_path, index=False)
    summary.to_csv(summary_path, index=False)
    comparison.to_csv(comparison_path, index=False)
    insurer_deltas.to_csv(insurer_deltas_path, index=False)
    train_row_stats.to_csv(train_row_stats_path, index=False)
    verification_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    write_variant_markdown(comparison, insurer_deltas, verification, report_path, params, selected_variants)

    print(f"Wrote {fold_scores_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {comparison_path}")
    print(f"Wrote {insurer_deltas_path}")
    print(f"Wrote {train_row_stats_path}")
    print(f"Wrote {verification_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
