# Project Agent Guide

## Objective

This repository is for the `Insurance Market Reverse Engineering` hackathon challenge described in `task.md`.

The goal is to:

1. Predict competitor insurance prices for Insurers `A` through `K`.
2. Understand competitor pricing behavior well enough to present strategic market insights.

The competition metric is `MAE`.

- Per-insurer MAE is computed only on rows where that insurer actually quoted.
- The public/private leaderboard uses a pooled MAE across all insurers.
- Missing target prices mean `no quote`; they are not zeros and must not be imputed as zeros.

## Data Layout

- `data/block1.csv`: training data with profile features, insurer deductibles, and insurer prices
- `data/block2.csv`: test/public leaderboard data with profile features and deductibles only
- `data/block3.csv`: test/private leaderboard data with profile features and deductibles only

Current known structure:

- `block1`: 155 columns
  - `quote_id`
  - 132 raw features
  - 11 deductible columns
  - 11 price target columns
- `block2` and `block3`: 144 columns
  - same feature space as `block1`
  - no `Insurer_*_price` columns

## Current State

The project already includes:

- initial EDA scripts and generated reports
- a locked preprocessing contract
- duplicate-profile analysis

Important generated project docs:

- `reports/block1_key_findings.md`
- `reports/preprocessing_contract.md`
- `reports/block1_duplicates.md`
- `reports/block1_price_correlations.md`
- `reports/block1_feature_combinations.md`
- `reports/block1_feature_combinations_figures.md`

## Key Decisions Already Made

### Preprocessing

Preprocessing is intentionally conservative for the first modeling baseline.

- `quote_id` is identifier-only, never a model feature.
- `Insurer_*_deductible` columns are kept as model features.
- `Insurer_*_price` columns are training targets only.
- Date columns are parsed explicitly with `%d/%m/%Y`.
- Yes/no columns are normalized to booleans.
- Numeric columns are left unscaled for the first baseline.
- Fully missing columns are dropped.
- Columns with more than `90%` missingness are dropped by default.
- Columns in the `80%` to `90%` missingness band are kept for now but flagged for review.

### Dropped Columns

The locked preprocessing contract currently drops:

- `postal_code_houses_owned_by_rental_association_ratio`
- `second_driver_birthdate`
- `second_driver_claim_free_years`
- `usage`
- `vehicle_inspection_number_of_deficiencies_found`
- `vehicle_is_taxi`
- `vehicle_number_of_wheels`
- `vehicle_number_plate`

### Derived Features Kept

Current low-risk derived features:

- `contractor_age`
- `vehicle_age_from_dates`
- `days_since_inspection_report`
- `days_to_inspection_expiry`

Second-driver derived features are not carried forward unless real second-driver data exists.

### Block Alignment

The locked preprocessing pipeline currently aligns all three blocks to:

- `139` shared non-target features
- `11` deductible features
- `11` price targets only in `block1`

See `reports/preprocessing_contract.md`.

## Duplicate Analysis

Duplicate analysis has already been run on `block1`.

Summary:

- total rows: `541,292`
- duplicate rows by raw profile: `191,740`
- duplicate raw-profile groups: `93,166`
- exact duplicate rows excluding `quote_id`: `143,669`
- exact duplicate groups excluding `quote_id`: `86,782`
- duplicate groups with identical deductibles and prices: `57,733`
- duplicate groups with some price/deductible variation: `35,433`

Implications:

- grouped validation is required to avoid leakage from repeated profiles
- do not blindly drop all repeated raw profiles
- it is reasonable to test dropping only exact duplicates excluding `quote_id` as an ablation

See `reports/block1_duplicates.md`.

## Main EDA Findings So Far

From `reports/block1_key_findings.md`:

- highest quote rate: Insurer `A` at `97.43%`
- lowest quote rate: Insurer `H` at `20.95%`
- lowest median price: Insurer `A` at `67.80`
- highest median price: Insurer `K` at `97.14`
- strongest deductible-price correlation observed so far: Insurer `C`

Coverage-specific early signals:

- `I` is cheap on `casco` and `limited_casco`
- `C` is cheap on `mtpl`
- `H` is expensive on `limited_casco`
- `K` is expensive on `mtpl`

These are EDA findings, not final modeling conclusions.

## Canonical Scripts

### Core EDA / preprocessing

- `scripts/eda_block1_schema.py`
- `scripts/eda_block1_preprocess.py`
- `scripts/eda_block1_visuals.py`
- `scripts/lock_preprocessing.py`
- `scripts/eda_block1_duplicates.py`

### Additional analysis

- `scripts/eda_block1_correlations.py`
- `scripts/eda_block1_feature_combinations.py`
- `scripts/eda_block1_combination_figures.py`
- `scripts/eda_block1_extra_plots.py`

### Convenience runner

- `run_all.py`

Note: `run_all.py` currently runs only:

- `eda_block1_preprocess.py`
- `eda_block1_schema.py`
- `eda_block1_visuals.py`

It does not currently run the preprocessing lock, duplicate analysis, correlations, or combination analysis.

## Recommended Commands

Regenerate the main block1 EDA outputs:

```bash
python3 run_all.py
```

Regenerate the locked preprocessing outputs:

```bash
python3 scripts/lock_preprocessing.py
```

Regenerate duplicate analysis outputs:

```bash
python3 scripts/eda_block1_duplicates.py
```

Regenerate the extra analysis outputs:

```bash
python3 scripts/eda_block1_correlations.py
python3 scripts/eda_block1_feature_combinations.py
python3 scripts/eda_block1_combination_figures.py
python3 scripts/eda_block1_extra_plots.py
```

## What Has Not Been Implemented Yet

The next major step is validation and baseline modeling.

Planned but not yet implemented:

- grouped cross-validation using a profile hash over raw shared inputs
- reusable insurer-wise MAE and pooled MAE scoring utilities
- fold diagnostics and leakage checks
- first insurer-by-insurer baseline models

## Guidance For Future Work

When extending this project:

- do not use `quote_id` as a feature
- do not fill missing target prices with zero
- do not assume repeated raw profiles are safe to collapse
- keep preprocessing shared across `block1`, `block2`, and `block3`
- prefer simple, reproducible baselines before heavier feature engineering
- treat local validation as unreliable until grouped CV is implemented

## Known Uncertainties

- review-band sparse context columns (`80%` to `90%` missing) still need empirical ablation
- the derived reference date is a dataset-level proxy, not a true quote timestamp
- exact-duplicate dropping may help efficiency, but should be tested, not assumed
- grouped validation is planned but not yet baked into the repository
