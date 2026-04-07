#!/usr/bin/env python3
"""Produce main EDA visualizations: missingness, quote rates, price distributions, and segment medians."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from eda_block1_common import (
    FIGURES_DIR,
    REPORTS_DIR,
    SEGMENT_COLUMNS,
    TABLES_DIR,
    deductible_columns,
    ensure_output_dirs,
    price_columns,
)
from eda_block1_preprocess import preprocess_block1
from eda_block1_schema import build_schema_summary


RANDOM_SEED = 42
MAX_PLOT_SAMPLE = 15000


def save_dataframe(frame: pd.DataFrame, name: str) -> Path:
    output_path = TABLES_DIR / name
    frame.to_csv(output_path, index=False)
    return output_path


def insurer_letter(column_name: str) -> str:
    return column_name.split("_")[1]


def sampled_price_long_frame(frame: pd.DataFrame, extra_columns: list[str] | None = None) -> pd.DataFrame:
    extra_columns = extra_columns or []
    rows = []
    for price_col in price_columns(frame.columns):
        insurer = insurer_letter(price_col)
        subset_columns = extra_columns + [price_col]
        subset = frame[subset_columns].dropna(subset=[price_col]).copy()
        if len(subset) > MAX_PLOT_SAMPLE:
            subset = subset.sample(MAX_PLOT_SAMPLE, random_state=RANDOM_SEED)
        subset = subset.rename(columns={price_col: "price"})
        subset["insurer"] = insurer
        rows.append(subset)
    return pd.concat(rows, ignore_index=True)


def build_missingness_table(frame: pd.DataFrame, schema: pd.DataFrame) -> pd.DataFrame:
    schema_indexed = schema.set_index("column")
    rows = []
    for column in frame.columns:
        rows.append(
            {
                "column": column,
                "column_group": schema_indexed.loc[column, "column_group"],
                "logical_type": schema_indexed.loc[column, "logical_type"],
                "missing_count": int(frame[column].isna().sum()),
                "missing_ratio": round(float(frame[column].isna().mean()), 6),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_ratio", "column"], ascending=[False, True])


def build_categorical_summary(frame: pd.DataFrame, schema: pd.DataFrame) -> pd.DataFrame:
    interesting_types = {"categorical", "boolean_like", "boolean", "string_high_cardinality"}
    categorical_columns = schema[schema["logical_type"].isin(interesting_types)]["column"].tolist()
    rows = []
    for column in categorical_columns:
        top_values = frame[column].astype("string").fillna("<NA>").value_counts().head(5)
        rows.append(
            {
                "column": column,
                "n_unique": int(frame[column].nunique(dropna=True)),
                "top_values": " | ".join([f"{idx}:{value}" for idx, value in top_values.items()]),
            }
        )
    return pd.DataFrame(rows).sort_values(["n_unique", "column"], ascending=[False, True])


def build_numeric_sanity_table(frame: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = frame.select_dtypes(include=["number", "boolean"]).columns.tolist()
    rows = []
    for column in numeric_columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        rows.append(
            {
                "column": column,
                "count": int(numeric.notna().sum()),
                "min": float(numeric.min()) if numeric.notna().any() else np.nan,
                "median": float(numeric.median()) if numeric.notna().any() else np.nan,
                "max": float(numeric.max()) if numeric.notna().any() else np.nan,
                "negative_count": int((numeric < 0).sum()),
                "zero_count": int((numeric == 0).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("column")


def build_quote_rate_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_rows = len(frame)
    for price_col in price_columns(frame.columns):
        insurer = insurer_letter(price_col)
        quoted = int(frame[price_col].notna().sum())
        rows.append(
            {
                "insurer": insurer,
                "quoted_rows": quoted,
                "quote_rate": round(quoted / total_rows, 6),
                "missing_rows": total_rows - quoted,
            }
        )
    return pd.DataFrame(rows).sort_values("insurer")


def build_price_summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for price_col in price_columns(frame.columns):
        insurer = insurer_letter(price_col)
        series = frame[price_col].dropna()
        rows.append(
            {
                "insurer": insurer,
                "count": int(series.shape[0]),
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "p10": round(float(series.quantile(0.10)), 4),
                "p50": round(float(series.quantile(0.50)), 4),
                "p90": round(float(series.quantile(0.90)), 4),
                "max": round(float(series.max()), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("insurer")


def build_deductible_relationship_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for deductible_col in deductible_columns(frame.columns):
        insurer = insurer_letter(deductible_col)
        price_col = f"Insurer_{insurer}_price"
        subset = frame[[deductible_col, price_col]].dropna()
        rows.append(
            {
                "insurer": insurer,
                "pair_count": int(len(subset)),
                "deductible_unique_values": int(subset[deductible_col].nunique(dropna=True)),
                "pearson_corr": round(float(subset[deductible_col].corr(subset[price_col])), 6)
                if len(subset) > 1
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("insurer")


def build_segment_summary(frame: pd.DataFrame, segment_column: str) -> pd.DataFrame:
    rows = []
    for price_col in price_columns(frame.columns):
        insurer = insurer_letter(price_col)
        subset = frame[[segment_column, price_col]].dropna(subset=[segment_column, price_col])
        if subset.empty:
            continue
        grouped = subset.groupby(segment_column, observed=False)[price_col]
        for segment_value, values in grouped:
            rows.append(
                {
                    "segment_column": segment_column,
                    "segment_value": str(segment_value),
                    "insurer": insurer,
                    "count": int(values.shape[0]),
                    "median_price": round(float(values.median()), 4),
                    "mean_price": round(float(values.mean()), 4),
                }
            )
    return pd.DataFrame(rows)


def build_quote_rate_by_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for price_col in price_columns(frame.columns):
        insurer = insurer_letter(price_col)
        grouped = frame.groupby("coverage", observed=False)[price_col].apply(lambda values: values.notna().mean())
        for coverage, rate in grouped.items():
            rows.append(
                {
                    "coverage": coverage,
                    "insurer": insurer,
                    "quote_rate": round(float(rate), 6),
                }
            )
    return pd.DataFrame(rows)


def plot_missingness(missingness: pd.DataFrame) -> None:
    subset = missingness[missingness["column_group"] == "raw_feature"].head(20)
    plt.figure(figsize=(12, 8))
    sns.barplot(data=subset, x="missing_ratio", y="column", hue=None, color="#4C78A8")
    plt.title("Top Missing Raw Columns")
    plt.xlabel("Missing ratio")
    plt.ylabel("Column")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missingness_top_columns.png", dpi=200)
    plt.close()


def plot_quote_rate(quote_rate: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    sns.barplot(data=quote_rate, x="insurer", y="quote_rate", color="#59A14F")
    plt.title("Quote Rate by Insurer")
    plt.xlabel("Insurer")
    plt.ylabel("Quote rate")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "quote_rate_by_insurer.png", dpi=200)
    plt.close()


def plot_price_boxplots(frame: pd.DataFrame) -> None:
    sample = sampled_price_long_frame(frame)
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=sample, x="insurer", y="price", showfliers=False)
    plt.title("Price Distribution by Insurer")
    plt.xlabel("Insurer")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "price_boxplot_by_insurer.png", dpi=200)
    plt.close()


def plot_price_histograms(frame: pd.DataFrame) -> None:
    sample = sampled_price_long_frame(frame)
    insurers = sorted(sample["insurer"].unique())
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(15, 14))
    axes = axes.flatten()
    for index, insurer in enumerate(insurers):
        ax = axes[index]
        insurer_prices = sample.loc[sample["insurer"] == insurer, "price"]
        ax.hist(insurer_prices, bins=40, color="#F28E2B", alpha=0.85)
        ax.set_title(f"Insurer {insurer}")
        ax.set_xlabel("Price")
        ax.set_ylabel("Count")
    for index in range(len(insurers), len(axes)):
        axes[index].axis("off")
    fig.suptitle("Sampled Price Histograms by Insurer", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "price_histograms_by_insurer.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_deductible_vs_price(frame: pd.DataFrame) -> None:
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(15, 14))
    axes = axes.flatten()

    for index, insurer in enumerate(sorted(insurer_letter(col) for col in deductible_columns(frame.columns))):
        ax = axes[index]
        deductible_col = f"Insurer_{insurer}_deductible"
        price_col = f"Insurer_{insurer}_price"
        subset = frame[[deductible_col, price_col]].dropna()
        if len(subset) > 10000:
            subset = subset.sample(10000, random_state=RANDOM_SEED)
        if subset.empty:
            ax.axis("off")
            continue
        ax.hexbin(subset[deductible_col], subset[price_col], gridsize=30, cmap="viridis", mincnt=1)
        ax.set_title(f"Insurer {insurer}")
        ax.set_xlabel("Deductible")
        ax.set_ylabel("Price")

    for index in range(11, len(axes)):
        axes[index].axis("off")

    fig.suptitle("Deductible vs Price by Insurer", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "deductible_vs_price_scatter_grid.png", dpi=200, bbox_inches="tight")
    plt.close()


def plot_quote_rate_by_coverage(coverage_rates: pd.DataFrame) -> None:
    pivot = coverage_rates.pivot(index="coverage", columns="insurer", values="quote_rate").sort_index()
    plt.figure(figsize=(10, 4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1)
    plt.title("Quote Rate by Coverage and Insurer")
    plt.xlabel("Insurer")
    plt.ylabel("Coverage")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "quote_rate_by_coverage_and_insurer.png", dpi=200)
    plt.close()


def plot_price_by_coverage(frame: pd.DataFrame) -> None:
    sample = sampled_price_long_frame(frame, extra_columns=["coverage"]).dropna(subset=["coverage"])
    plt.figure(figsize=(14, 7))
    sns.boxplot(data=sample, x="coverage", y="price", hue="insurer", showfliers=False)
    plt.title("Price by Coverage and Insurer")
    plt.xlabel("Coverage")
    plt.ylabel("Price")
    plt.legend(title="Insurer", ncol=4)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "price_by_coverage.png", dpi=200)
    plt.close()


def plot_segment_medians(segment_summary: pd.DataFrame, segment_column: str, filename: str, title: str) -> None:
    subset = segment_summary[segment_summary["segment_column"] == segment_column].copy()
    if subset.empty:
        return
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=subset, x="segment_value", y="median_price", hue="insurer", marker="o")
    plt.title(title)
    plt.xlabel(segment_column)
    plt.ylabel("Median price")
    plt.legend(title="Insurer", ncol=4)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=200)
    plt.close()


def write_findings_markdown(
    frame: pd.DataFrame,
    missingness: pd.DataFrame,
    quote_rate: pd.DataFrame,
    price_summary: pd.DataFrame,
    deductible_relationship: pd.DataFrame,
    segment_summary: pd.DataFrame,
) -> None:
    findings_path = REPORTS_DIR / "block1_key_findings.md"
    top_missing = missingness.head(10)
    highest_quote = quote_rate.sort_values("quote_rate", ascending=False).iloc[0]
    lowest_quote = quote_rate.sort_values("quote_rate", ascending=True).iloc[0]
    cheapest = price_summary.sort_values("p50", ascending=True).iloc[0]
    priciest = price_summary.sort_values("p50", ascending=False).iloc[0]
    most_variable = price_summary.sort_values("std", ascending=False).iloc[0]
    strongest_deductible = deductible_relationship.dropna(subset=["pearson_corr"]).reindex(
        deductible_relationship["pearson_corr"].abs().sort_values(ascending=False).index
    ).iloc[0]

    coverage_summary = segment_summary[segment_summary["segment_column"] == "coverage"]
    coverage_lines = []
    if not coverage_summary.empty:
        for coverage in sorted(coverage_summary["segment_value"].unique()):
            subset = coverage_summary[coverage_summary["segment_value"] == coverage]
            cheapest_row = subset.sort_values("median_price").iloc[0]
            priciest_row = subset.sort_values("median_price", ascending=False).iloc[0]
            coverage_lines.append(
                f"- `{coverage}`: lowest median price is Insurer `{cheapest_row['insurer']}` at `{cheapest_row['median_price']:.2f}`, "
                f"highest is Insurer `{priciest_row['insurer']}` at `{priciest_row['median_price']:.2f}`."
            )

    lines = [
        "# Block1 Key Findings",
        "",
        "## Dataset Overview",
        "",
        f"- Rows: `{len(frame):,}`",
        f"- Columns after preprocessing: `{frame.shape[1]}`",
        f"- Target columns: `{', '.join(price_columns(frame.columns))}`",
        f"- Deductible columns: `{', '.join(deductible_columns(frame.columns))}`",
        "",
        "## Data Quality",
        "",
        "- The most-missing columns are concentrated in second-driver fields and some location/context attributes.",
    ]

    for _, row in top_missing.iterrows():
        lines.append(f"- `{row['column']}`: missing ratio `{row['missing_ratio']:.2%}`")

    lines.extend(
        [
            "",
            "## Insurer Participation",
            "",
            f"- Highest quote rate: Insurer `{highest_quote['insurer']}` at `{highest_quote['quote_rate']:.2%}`.",
            f"- Lowest quote rate: Insurer `{lowest_quote['insurer']}` at `{lowest_quote['quote_rate']:.2%}`.",
            "- See `reports/figures/quote_rate_by_insurer.png` and `reports/figures/quote_rate_by_coverage_and_insurer.png` for coverage-specific differences.",
            "",
            "## Price Behavior",
            "",
            f"- Lowest median price: Insurer `{cheapest['insurer']}` at `{cheapest['p50']:.2f}`.",
            f"- Highest median price: Insurer `{priciest['insurer']}` at `{priciest['p50']:.2f}`.",
            f"- Highest price variability: Insurer `{most_variable['insurer']}` with std `{most_variable['std']:.2f}`.",
            f"- Strongest deductible-price correlation: Insurer `{strongest_deductible['insurer']}` with Pearson correlation `{strongest_deductible['pearson_corr']:.3f}`.",
            "",
            "## Segment Insights",
            "",
        ]
    )

    lines.extend(coverage_lines if coverage_lines else ["- Coverage-level summaries were not available."])
    lines.extend(
        [
            "- Additional segment summaries are saved in `reports/tables/segment_summary_*.csv` for claim-free years, driver age, vehicle age, vehicle value, mileage, and urban category.",
            "",
            "## Modeling Implications",
            "",
            "- Keep insurer targets separate because quote rates and price distributions differ materially across insurers.",
            "- Keep deductible columns as insurer-specific inputs; at least some insurers show a meaningful deductible-price relationship.",
            "- Preserve nullable target prices because null means `no quote`, not zero price.",
            "",
            "## Presentation-Ready Takeaways",
            "",
            "- Competitors differ both in how often they quote and in the level and spread of their premiums.",
            "- Coverage, claim history, driver age, vehicle value, and mileage should be among the first segment dimensions shown in slides.",
            "- The generated figures provide a clean first pass for both model planning and the strategy narrative.",
        ]
    )

    findings_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")

    frame, _ = preprocess_block1()
    schema = build_schema_summary(frame)

    missingness = build_missingness_table(frame, schema)
    categorical_summary = build_categorical_summary(frame, schema)
    numeric_sanity = build_numeric_sanity_table(frame)
    quote_rate = build_quote_rate_table(frame)
    price_summary = build_price_summary_table(frame)
    deductible_relationship = build_deductible_relationship_table(frame)
    coverage_quote_rate = build_quote_rate_by_coverage(frame)

    save_dataframe(missingness, "block1_missingness_summary.csv")
    save_dataframe(categorical_summary, "block1_categorical_summary.csv")
    save_dataframe(numeric_sanity, "block1_numeric_sanity_summary.csv")
    save_dataframe(quote_rate, "block1_quote_rate_summary.csv")
    save_dataframe(price_summary, "block1_price_summary.csv")
    save_dataframe(deductible_relationship, "block1_deductible_price_relationship.csv")
    save_dataframe(coverage_quote_rate, "block1_quote_rate_by_coverage.csv")

    segment_frames = []
    for segment_column in SEGMENT_COLUMNS:
        if segment_column not in frame.columns:
            continue
        segment_frame = build_segment_summary(frame, segment_column)
        if segment_frame.empty:
            continue
        segment_frames.append(segment_frame)
        save_dataframe(segment_frame, f"segment_summary_{segment_column}.csv")

    all_segments = pd.concat(segment_frames, ignore_index=True) if segment_frames else pd.DataFrame()

    plot_missingness(missingness)
    plot_quote_rate(quote_rate)
    plot_price_boxplots(frame)
    plot_price_histograms(frame)
    plot_deductible_vs_price(frame)
    plot_quote_rate_by_coverage(coverage_quote_rate)
    plot_price_by_coverage(frame)
    plot_segment_medians(
        all_segments,
        "claim_free_years_bin",
        "price_by_claim_free_years_bin.png",
        "Median Price by Claim-Free Years Bin",
    )
    plot_segment_medians(
        all_segments,
        "contractor_age_bin",
        "price_by_driver_age_bin.png",
        "Median Price by Driver Age Bin",
    )
    plot_segment_medians(
        all_segments,
        "vehicle_value_new_bin",
        "price_by_vehicle_value_bin.png",
        "Median Price by Vehicle Value Bin",
    )

    write_findings_markdown(frame, missingness, quote_rate, price_summary, deductible_relationship, all_segments)

    print("Wrote structural summaries, segment summaries, figures, and markdown findings.")


if __name__ == "__main__":
    main()
