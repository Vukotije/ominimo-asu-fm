#!/usr/bin/env python3
"""Analyze duplicate and near-duplicate raw profiles in Block 1."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from eda_block1_common import FIGURES_DIR, TABLES_DIR, ensure_output_dirs, load_block_csv


def raw_profile_columns(columns: list[str]) -> tuple[list[str], list[str], list[str]]:
    price_cols = [column for column in columns if column.endswith("_price")]
    deductible_cols = [column for column in columns if column.endswith("_deductible")]
    raw_cols = [column for column in columns if column not in ["quote_id", *price_cols, *deductible_cols]]
    return raw_cols, deductible_cols, price_cols


def build_summary_table(summary: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [{"metric": metric, "value": value} for metric, value in summary.items()]
    )


def plot_group_size_distribution(group_size_counts: pd.Series) -> None:
    plot_df = group_size_counts.rename_axis("group_size").reset_index(name="group_count")
    plot_df = plot_df[plot_df["group_size"] > 1].copy()
    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_df.head(15), x="group_size", y="group_count", color="#4C78A8")
    plt.title("Duplicate Raw-Profile Group Sizes")
    plt.xlabel("Rows in duplicate group")
    plt.ylabel("Number of groups")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block1_duplicate_group_sizes.png", dpi=200)
    plt.close()


def plot_duplicate_outcomes(exact_group_count: int, varying_group_count: int) -> None:
    plot_df = pd.DataFrame(
        {
            "duplicate_group_type": ["all_targets_and_deductibles_same", "any_target_or_deductible_varies"],
            "group_count": [exact_group_count, varying_group_count],
        }
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(data=plot_df, x="duplicate_group_type", y="group_count", color="#59A14F")
    plt.title("Duplicate Raw Profiles: Stable vs Varying Outcomes")
    plt.xlabel("Duplicate group type")
    plt.ylabel("Number of groups")
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "block1_duplicate_group_outcomes.png", dpi=200)
    plt.close()


def write_markdown_report(
    summary: dict,
    insurer_variation: pd.DataFrame,
    exact_duplicate_examples: pd.DataFrame,
) -> None:
    report_path = FIGURES_DIR.parent / "block1_duplicates.md"
    most_variable = insurer_variation.sort_values("duplicate_groups_with_variation", ascending=False).iloc[0]
    least_variable = insurer_variation.sort_values("duplicate_groups_with_variation", ascending=True).iloc[0]
    lines = [
        "# Block1 Duplicate Analysis",
        "",
        "## Overview",
        "",
        f"- Total rows: `{summary['total_rows']:,}`",
        f"- Duplicate rows by raw profile: `{summary['duplicate_rows_by_raw_profile']:,}`",
        f"- Duplicate raw-profile groups: `{summary['duplicate_groups_by_raw_profile']:,}`",
        f"- Exact duplicate rows excluding `quote_id`: `{summary['exact_duplicate_rows_excluding_quote_id']:,}`",
        f"- Exact duplicate groups excluding `quote_id`: `{summary['exact_duplicate_groups_excluding_quote_id']:,}`",
        "",
        "## What This Means",
        "",
        f"- `{summary['duplicate_groups_with_all_same_targets_and_deductibles']:,}` duplicate raw-profile groups have identical observed deductibles and prices across repeated rows.",
        f"- `{summary['duplicate_groups_with_any_target_or_deductible_variation']:,}` duplicate raw-profile groups show some variation in at least one insurer price or deductible.",
        f"- Safe-to-drop candidate rows are the exact duplicates excluding `quote_id`; that affects `{summary['exact_duplicate_rows_excluding_quote_id']:,}` rows.",
        "- Repeated raw profiles with changing targets should not be collapsed blindly because they encode hidden variation not visible in the raw inputs.",
        "",
        "## Insurer Variation",
        "",
        f"- Most duplicate-group variation appears for Insurer `{most_variable['insurer']}` with `{most_variable['duplicate_groups_with_variation']:,}` groups showing changed price or quote status.",
        f"- Least duplicate-group variation appears for Insurer `{least_variable['insurer']}` with `{least_variable['duplicate_groups_with_variation']:,}` groups showing changed price or quote status.",
        "",
        "## Recommendation",
        "",
        "- Keep grouped validation no matter what; duplicate raw profiles must stay in the same fold.",
        "- Do not drop all repeated raw profiles for baseline modeling.",
        "- It is reasonable to test dropping only exact duplicates excluding `quote_id` as a controlled ablation, because those rows contribute duplicate weight but no extra information.",
        "- Keep a comparison between `full training data` and `exact-deduplicated training data` rather than deciding upfront.",
        "",
        "## Exact Duplicate Examples",
        "",
    ]

    if exact_duplicate_examples.empty:
        lines.append("- No exact duplicate examples were captured.")
    else:
        for _, row in exact_duplicate_examples.iterrows():
            lines.append(
                f"- Full duplicate hash `{row['full_hash']}` appears `{row['group_size']}` times; sample `quote_id` values: `{row['quote_ids']}`."
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")

    frame = load_block_csv("block1")
    raw_cols, deductible_cols, price_cols = raw_profile_columns(list(frame.columns))
    full_cols = [column for column in frame.columns if column != "quote_id"]

    raw_hash = pd.util.hash_pandas_object(frame[raw_cols], index=False)
    full_hash = pd.util.hash_pandas_object(frame[full_cols], index=False)

    raw_counts = raw_hash.value_counts().sort_index()
    full_counts = full_hash.value_counts().sort_index()
    duplicate_raw_group_mask = raw_counts > 1
    duplicate_full_group_mask = full_counts > 1

    variation_matrix = (
        pd.concat([raw_hash.rename("raw_hash"), frame[deductible_cols + price_cols]], axis=1)
        .groupby("raw_hash")[deductible_cols + price_cols]
        .nunique(dropna=False)
    )
    any_variation = (variation_matrix > 1).any(axis=1).reindex(raw_counts.index, fill_value=False)

    exact_duplicate_examples = (
        pd.concat([full_hash.rename("full_hash"), frame[["quote_id"]]], axis=1)
        .groupby("full_hash")["quote_id"]
        .agg(group_size="size", quote_ids=lambda values: " | ".join(map(str, values.head(5).tolist())))
        .reset_index()
    )
    exact_duplicate_examples = exact_duplicate_examples[exact_duplicate_examples["group_size"] > 1].sort_values(
        "group_size", ascending=False
    ).head(10)

    insurer_variation_rows = []
    for price_col in price_cols:
        insurer = price_col.split("_")[1]
        insurer_variation = (variation_matrix[price_col] > 1).reindex(raw_counts.index, fill_value=False)
        insurer_variation_rows.append(
            {
                "insurer": insurer,
                "duplicate_groups_with_variation": int((duplicate_raw_group_mask & insurer_variation).sum()),
                "duplicate_rows_in_varying_groups": int(raw_counts[duplicate_raw_group_mask & insurer_variation].sum()),
            }
        )

    insurer_variation = pd.DataFrame(insurer_variation_rows).sort_values("insurer")
    group_size_distribution = raw_counts[duplicate_raw_group_mask].value_counts().sort_index()

    summary = {
        "total_rows": int(len(frame)),
        "unique_raw_profiles": int(raw_counts.shape[0]),
        "duplicate_rows_by_raw_profile": int(raw_hash.duplicated().sum()),
        "duplicate_groups_by_raw_profile": int(duplicate_raw_group_mask.sum()),
        "exact_duplicate_rows_excluding_quote_id": int(full_hash.duplicated().sum()),
        "exact_duplicate_groups_excluding_quote_id": int(duplicate_full_group_mask.sum()),
        "duplicate_groups_with_all_same_targets_and_deductibles": int(
            (duplicate_raw_group_mask & ~any_variation).sum()
        ),
        "duplicate_groups_with_any_target_or_deductible_variation": int(
            (duplicate_raw_group_mask & any_variation).sum()
        ),
        "rows_in_duplicate_groups_with_all_same_targets_and_deductibles": int(
            raw_counts[duplicate_raw_group_mask & ~any_variation].sum()
        ),
        "rows_in_duplicate_groups_with_any_target_or_deductible_variation": int(
            raw_counts[duplicate_raw_group_mask & any_variation].sum()
        ),
        "largest_duplicate_raw_profile_group_size": int(raw_counts[duplicate_raw_group_mask].max()),
        "largest_exact_duplicate_group_size": int(full_counts[duplicate_full_group_mask].max()),
    }

    build_summary_table(summary).to_csv(TABLES_DIR / "block1_duplicate_summary.csv", index=False)
    group_size_distribution.rename_axis("group_size").reset_index(name="group_count").to_csv(
        TABLES_DIR / "block1_duplicate_group_size_distribution.csv",
        index=False,
    )
    insurer_variation.to_csv(TABLES_DIR / "block1_duplicate_target_variation_by_insurer.csv", index=False)
    exact_duplicate_examples.to_csv(TABLES_DIR / "block1_exact_duplicate_examples.csv", index=False)
    (TABLES_DIR / "block1_duplicate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_group_size_distribution(group_size_distribution)
    plot_duplicate_outcomes(
        summary["duplicate_groups_with_all_same_targets_and_deductibles"],
        summary["duplicate_groups_with_any_target_or_deductible_variation"],
    )
    write_markdown_report(summary, insurer_variation, exact_duplicate_examples)

    print(f"Wrote {TABLES_DIR / 'block1_duplicate_summary.csv'}")
    print(f"Wrote {TABLES_DIR / 'block1_duplicate_target_variation_by_insurer.csv'}")
    print(f"Wrote {FIGURES_DIR / 'block1_duplicate_group_sizes.png'}")
    print(f"Wrote {FIGURES_DIR.parent / 'block1_duplicates.md'}")


if __name__ == "__main__":
    main()
