#!/usr/bin/env python3

"""Correlations between features and quoted price (Block 1)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from eda_block1_common import TABLES_DIR, deductible_columns, ensure_output_dirs, price_columns
from eda_block1_preprocess import preprocess_block1

REPORT_PATH = TABLES_DIR.parent / "block1_price_correlations.md"
LONG_SAMPLE_SIZE = 500_000
RANDOM_SEED = 42

CATEGORICAL_VS_PRICE = [
    "coverage",
    "payment_frequency",
    "usage",
    "postal_code_urban_category",
    "vehicle_fuel_type",
    "province",
]


def _insurer_letter_from_price_col(name: str) -> str:
    return name.split("_")[1]


def _numeric_feature_mask(columns: pd.Index, *, exclude_deductibles: bool) -> list[str]:
    skip_prefix = ("Insurer_",)
    skip_exact = {"quote_id", "median_quoted_price", "price", "deductible"}
    out: list[str] = []
    for column in columns:
        if column in skip_exact:
            continue
        if column.startswith(skip_prefix) and exclude_deductibles:
            continue
        if column.endswith("_price") and column.startswith("Insurer_"):
            continue
        out.append(column)
    return out


def _feature_matrix(frame: pd.DataFrame, *, exclude_deductibles: bool) -> tuple[pd.DataFrame, list[str]]:
    candidates = _numeric_feature_mask(frame.columns, exclude_deductibles=exclude_deductibles)
    subset = frame[candidates].copy()
    for column in subset.columns:
        if subset[column].dtype == "boolean" or str(subset[column].dtype) == "BooleanDtype":
            subset[column] = subset[column].astype("float64")
    numeric = subset.select_dtypes(include=[np.number]).copy()
    # Drop duplicate / constant columns after coercion
    keep = []
    for column in numeric.columns:
        series = numeric[column]
        if series.notna().sum() < 2:
            continue
        if series.nunique(dropna=True) <= 1:
            continue
        keep.append(column)
    return numeric[keep], keep


def _corr_table(features: pd.DataFrame, target: pd.Series, method: str) -> pd.DataFrame:
    aligned = features.join(target.rename("target"), how="inner")
    y = aligned["target"]
    x = aligned.drop(columns=["target"])
    # Spearman via ranks avoids a SciPy dependency (pandas may call scipy for method="spearman").
    if method == "spearman":
        x = x.rank()
        y = y.rank()
        corrs = x.corrwith(y, method="pearson")
    else:
        corrs = x.corrwith(y, method=method)
    counts = x.notna().mul(y.notna(), axis=0).sum()
    out = pd.DataFrame(
        {
            "feature": corrs.index,
            "correlation": corrs.values,
            "abs_correlation": np.abs(corrs.values),
            "n_pairwise": counts.reindex(corrs.index).values.astype(int),
        }
    )
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["correlation"])
    return out.sort_values("abs_correlation", ascending=False).reset_index(drop=True)


def _eta_squared(category: pd.Series, numeric: pd.Series) -> tuple[float, int]:
    """Correlation ratio eta^2 for categorical vs numeric (0..1)."""
    mask = category.notna() & numeric.notna()
    c = category[mask].astype("string")
    y = numeric[mask].astype(float)
    if len(y) < 2 or c.nunique() < 2:
        return float("nan"), int(mask.sum())
    overall_mean = y.mean()
    ss_total = ((y - overall_mean) ** 2).sum()
    if ss_total == 0:
        return float("nan"), int(len(y))
    ss_between = 0.0
    for _, group in y.groupby(c):
        ss_between += len(group) * (group.mean() - overall_mean) ** 2
    return float(ss_between / ss_total), int(len(y))


def build_median_price_correlations(frame: pd.DataFrame) -> dict:
    prices = price_columns(frame.columns)
    frame = frame.copy()
    frame["median_quoted_price"] = frame[prices].median(axis=1, skipna=True)
    usable = frame[frame["median_quoted_price"].notna()]
    features, _ = _feature_matrix(usable, exclude_deductibles=True)
    target = usable["median_quoted_price"]
    # Align indices
    features = features.reindex(target.index)
    pearson = _corr_table(features, target, "pearson")
    spearman = _corr_table(features, target, "spearman")

    eta_rows = []
    for column in CATEGORICAL_VS_PRICE:
        if column not in usable.columns:
            continue
        eta2, n = _eta_squared(usable[column], usable["median_quoted_price"])
        eta_rows.append(
            {
                "feature": column,
                "eta_squared_vs_median_price": round(eta2, 6) if np.isfinite(eta2) else np.nan,
                "n_non_null": n,
            }
        )
    eta_df = pd.DataFrame(eta_rows).sort_values("eta_squared_vs_median_price", ascending=False, na_position="last")

    return {
        "n_rows_with_quote": int(len(usable)),
        "pearson": pearson,
        "spearman": spearman,
        "eta_squared": eta_df,
    }


def build_long_quote_correlations(frame: pd.DataFrame) -> dict:
    """Stack insurer quotes by sampling per insurer (avoids wide melt memory)."""
    price_cols = price_columns(frame.columns)
    _, feature_names = _feature_matrix(frame, exclude_deductibles=True)
    n_insurers = max(len(price_cols), 1)
    per_cap = max(1, LONG_SAMPLE_SIZE // n_insurers)

    chunks: list[pd.DataFrame] = []
    for price_col in price_cols:
        letter = _insurer_letter_from_price_col(price_col)
        ded_col = f"Insurer_{letter}_deductible"
        if ded_col not in frame.columns:
            continue
        cols = [column for column in feature_names if column in frame.columns] + [price_col, ded_col]
        sub = frame[cols].dropna(subset=[price_col]).copy()
        sub = sub.rename(columns={price_col: "price", ded_col: "deductible"})
        if len(sub) > per_cap:
            sub = sub.sample(per_cap, random_state=RANDOM_SEED + ord(letter))
        chunks.append(sub)

    quoted = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    if len(quoted) > LONG_SAMPLE_SIZE:
        quoted = quoted.sample(LONG_SAMPLE_SIZE, random_state=RANDOM_SEED)

    if quoted.empty:
        empty = pd.DataFrame(columns=["feature", "correlation", "abs_correlation", "n_pairwise"])
        return {"long_sample_rows": 0, "pearson": empty, "spearman": empty}

    features = quoted[[column for column in feature_names if column in quoted.columns]].copy()
    for column in features.columns:
        if features[column].dtype == "boolean" or str(features[column].dtype) == "BooleanDtype":
            features[column] = features[column].astype("float64")
    features["deductible"] = pd.to_numeric(quoted["deductible"], errors="coerce")
    features = features.select_dtypes(include=[np.number])
    target = quoted["price"].astype(float)

    pearson = _corr_table(features, target, "pearson")
    spearman = _corr_table(features, target, "spearman")

    return {
        "long_sample_rows": int(len(quoted)),
        "pearson": pearson,
        "spearman": spearman,
    }


def _top_lines(table: pd.DataFrame, n: int = 25) -> list[str]:
    lines: list[str] = []
    for _, row in table.head(n).iterrows():
        c = row["correlation"]
        lines.append(
            f"| `{row['feature']}` | {c:.4f} | {int(row['n_pairwise']):,} |"
        )
    return lines


def write_report(median_block: dict, long_block: dict) -> None:
    top_n = 25
    mp = median_block["pearson"].head(top_n)
    ms = median_block["spearman"].head(top_n)
    lp = long_block["pearson"].head(top_n)
    ls = long_block["spearman"].head(top_n)

    lines = [
        "# Block 1 — Feature correlations with price",
        "",
        "Targets and methodology:",
        "",
        "- **Median quoted price** (per `quote_id`): median of non-null `Insurer_*_price` values. "
        "Useful for a single-number summary per quote; insurer-specific deductibles are excluded as predictors here "
        "because they are not aligned with a pooled median.",
        f"- **Long quotes (sample)**: up to `{LONG_SAMPLE_SIZE:,}` insurer-quote rows with a non-null price; "
        "includes the **deductible for that same insurer** as a feature. Pearson / Spearman measure linear / "
        "monotonic association on the sample.",
        "",
        f"- Rows with at least one quote used for median-price correlations: `{median_block['n_rows_with_quote']:,}`.",
        f"- Long-format sample size: `{long_block['long_sample_rows']:,}`.",
        "",
        "## Strongest Pearson correlations with **median quoted price**",
        "",
        "| Feature | Pearson r | n (pairwise) |",
        "| --- | ---: | ---: |",
        *_top_lines(median_block["pearson"], top_n),
        "",
        "## Strongest Spearman correlations with **median quoted price**",
        "",
        "| Feature | Spearman rho | n (pairwise) |",
        "| --- | ---: | ---: |",
        *_top_lines(median_block["spearman"], top_n),
        "",
        "## Categorical association with median price (eta-squared)",
        "",
        "Eta-squared is the proportion of variance in median price explained between categories (0 to 1).",
        "",
        "| Feature | eta² | n (non-null pairs) |",
        "| --- | ---: | ---: |",
    ]

    for _, row in median_block["eta_squared"].iterrows():
        eta = row["eta_squared_vs_median_price"]
        eta_s = f"{eta:.4f}" if pd.notna(eta) else ""
        lines.append(f"| `{row['feature']}` | {eta_s} | {int(row['n_non_null']):,} |")

    lines.extend(
        [
            "",
            f"## Strongest Pearson correlations with **quoted price** (long sample, top {top_n})",
            "",
            "| Feature | Pearson r | n (pairwise) |",
            "| --- | ---: | ---: |",
            *_top_lines(long_block["pearson"], top_n),
            "",
            f"## Strongest Spearman correlations with **quoted price** (long sample, top {top_n})",
            "",
            "| Feature | Spearman rho | n (pairwise) |",
            "| --- | ---: | ---: |",
            *_top_lines(long_block["spearman"], top_n),
            "",
            "## Files",
            "",
            "- `reports/tables/block1_correlation_median_price_pearson.csv`",
            "- `reports/tables/block1_correlation_median_price_spearman.csv`",
            "- `reports/tables/block1_correlation_median_price_eta_squared.csv`",
            "- `reports/tables/block1_correlation_long_quotes_pearson.csv`",
            "- `reports/tables/block1_correlation_long_quotes_spearman.csv`",
            "",
        ],
    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_output_dirs()
    frame, _ = preprocess_block1()

    median_block = build_median_price_correlations(frame)
    long_block = build_long_quote_correlations(frame)

    median_block["pearson"].to_csv(TABLES_DIR / "block1_correlation_median_price_pearson.csv", index=False)
    median_block["spearman"].to_csv(TABLES_DIR / "block1_correlation_median_price_spearman.csv", index=False)
    median_block["eta_squared"].to_csv(TABLES_DIR / "block1_correlation_median_price_eta_squared.csv", index=False)
    long_block["pearson"].to_csv(TABLES_DIR / "block1_correlation_long_quotes_pearson.csv", index=False)
    long_block["spearman"].to_csv(TABLES_DIR / "block1_correlation_long_quotes_spearman.csv", index=False)

    meta_out = {
        "median_price_rows": median_block["n_rows_with_quote"],
        "long_sample_rows": long_block["long_sample_rows"],
        "long_sample_cap": LONG_SAMPLE_SIZE,
    }
    (TABLES_DIR / "block1_correlation_run_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    write_report(median_block, long_block)

    print(f"Wrote correlation tables under {TABLES_DIR}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
