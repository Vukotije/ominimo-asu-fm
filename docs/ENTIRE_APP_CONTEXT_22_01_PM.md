# Insurance price prediction — current app context

This document reflects the **current repository structure and active modeling path**.
It is intentionally focused on the current stage: **finding largest errors and poorly fitting segments**.

---

## Project status and objective

- Task: predict insurer prices for `Insurer_A_price` to `Insurer_K_price`.
- Metric: MAE (per insurer and pooled across insurers).
- Current phase: keep a stable baseline/CV pipeline and use residual analysis to identify where fit is weakest.
- Modeling pattern: separate CatBoost model per insurer (no multi-output model).

---

## Active execution path (use this as source of truth)

1. `scripts/lock_preprocessing.py`
   - Locks the preprocessing contract and column policy used later by train/predict.
2. `scripts/build_validation_folds.py`
   - Builds grouped CV folds (`reports/tables/block1_grouped_cv_folds.csv`) via profile hashing.
3. `scripts/train_catboost_baselines.py`
   - Runs grouped CV and writes fold/summary/OOF artifacts.
4. `scripts/analyze_baseline_residuals.py`
   - Finds hardest insurers, hardest segments, bias hotspots, and worst rows from OOF outputs.
5. `scripts/train_catboost_final_models.py`
   - Trains full-data models for submission artifacts.
6. `scripts/predict_catboost_blocks.py`
   - Loads saved bundles and generates block2/block3 submissions.

If your goal is model quality debugging, steps 3 and 4 are the critical loop.

---

## Data and preprocessing contract

- Input data convention:
  - `data/block1.csv`: train with targets.
  - `data/block2.csv`, `data/block3.csv`: inference blocks without target prices.
- Shared preprocessing logic lives in `scripts/eda_block1_common.py`.
- Locked policy path is `reports/tables/preprocessing_column_policy.csv`.
- Training/inference both load blocks through locked policy application (`load_locked_block` path), so preprocessing remains aligned.

---

## Feature system (current)

Feature selection and model helpers are centralized in `scripts/train_baseline_utils.py`.

- Feature variants are controlled by `--feature-variant`.
- The strong variant in use is usually `engineered_v1_all_deductibles`.
- This variant includes:
  - kept raw columns (including review-band sparse columns),
  - kept derived columns,
  - all deductible columns `Insurer_A_deductible` ... `Insurer_K_deductible`,
  - engineered `fe_*` columns (when engineering is enabled).

Engineered features are built in `scripts/feature_engineering.py` using grouped transforms (cross-deductible stats, interactions, risk flags, nonlinear transforms, geo compression, frequency encoding, etc.).

---

## Validation and training behavior

### Grouped CV (`scripts/train_catboost_baselines.py`)

- Default split mode is grouped 5-fold using `block1_grouped_cv_folds.csv`.
- Grouping is profile-hash based to reduce leakage from repeated profiles.
- Supports quality-focused flags:
  - `--target-encoding`
  - `--split-by-coverage`
  - `--log-target`
  - `--params-preset tuned`
- Main outputs:
  - `reports/tables/<prefix>_summary.csv`
  - `reports/tables/<prefix>_fold_scores.csv`
  - `reports/tables/<prefix>_oof_predictions.csv`
  - `reports/<prefix>.md`

### Final training (`scripts/train_catboost_final_models.py`)

- Trains one full-data model per insurer and saves bundles under:
  - `artifacts/models/<output_prefix>/`
- Stores per-model metadata + `run_metadata.json` + copied preprocessing policy.

### Inference (`scripts/predict_catboost_blocks.py`)

- Loads bundles from `artifacts/models/<output_prefix>/`.
- Applies feature engineering if `run_metadata.json` says engineered features were used.
- Writes block predictions to `submissions/`.

---

## Error hotspot and poor-fit analysis (current focus)

Primary script: `scripts/analyze_baseline_residuals.py`

What it currently does:

- Builds residual long table from OOF predictions (`residual = y_true - y_pred`).
- Produces insurer-level error summary (MAE, residual stats, p90/p95 abs error).
- Produces segment-level MAE/bias summary across:
  - `coverage`
  - binned `claim_free_years`
  - binned `contractor_age`
  - binned `vehicle_value_new`
  - binned `vehicle_planned_annual_mileage`
  - `postal_code_urban_category`
- Exports top largest-error rows (`*_worst_rows.csv`) for manual inspection.
- Writes markdown report with:
  - hardest insurers,
  - hardest segments,
  - under/overprediction hotspots,
  - verification checks.

Important usage note:

- Defaults are set to `catboost_20min_probe_*` files.
- For new runs, pass explicit `--oof-path`, `--summary-path`, and `--output-prefix` to avoid reading stale artifacts.

---

## Scripts to prioritize vs skip

### Prioritize now

- `scripts/lock_preprocessing.py`
- `scripts/build_validation_folds.py`
- `scripts/train_catboost_baselines.py`
- `scripts/analyze_baseline_residuals.py`
- `scripts/train_catboost_final_models.py`
- `scripts/predict_catboost_blocks.py`
- `scripts/train_baseline_utils.py`
- `scripts/feature_engineering.py`
- `scripts/validation_utils.py`
- `scripts/eda_block1_common.py`

### Usually skip for current phase (legacy/side-path)

These are useful for one-off EDA exploration, but not needed in the active error-debug loop:

- `run_all.py` (only runs three EDA scripts; not full pipeline)
- `scripts/eda_block1_preprocess.py`
- `scripts/eda_block1_schema.py`
- `scripts/eda_block1_visuals.py`
- `scripts/eda_block1_duplicates.py`
- `scripts/eda_block1_correlations.py`
- `scripts/eda_block1_feature_combinations.py`
- `scripts/eda_block1_combination_figures.py`
- `scripts/eda_block1_extra_plots.py`
- `scripts/run_feature_variant_matrix.py` (broader experiment runner)
- `scripts/run_fe_ablation.py` (ablation runner)

---

## Current known mismatches / risks

1. CV-to-final mismatch:
   - CV supports `--split-by-coverage`, `--target-encoding`, `--log-target`.
   - Final training/inference path does not currently mirror those options.
2. Residual script defaults:
   - Defaults can accidentally point to older probe artifacts if flags are not passed.
3. Documentation drift:
   - `AGENT.md` includes outdated notes saying grouped CV/modeling were not implemented.
   - Treat this file (`ENTIRE_APP_CONTEXT_22_01_PM.md`) as current context.

---

## Working commands for current stage

Grouped CV run (quality-focused):

```bash
python3 scripts/train_catboost_baselines.py \
  --feature-variant engineered_v1_all_deductibles \
  --params-preset tuned \
  --target-encoding \
  --split-by-coverage \
  --output-prefix <prefix>
```

Residual analysis on that run:

```bash
python3 scripts/analyze_baseline_residuals.py \
  --oof-path reports/tables/<prefix>_oof_predictions.csv \
  --summary-path reports/tables/<prefix>_summary.csv \
  --output-prefix <prefix>_residuals
```

---

## Practical review loop for "where errors are largest"

1. Run CV with explicit `--output-prefix`.
2. Run residual analysis for the same prefix.
3. Inspect:
   - `*_insurer_summary.csv` for hardest insurers,
   - `*_segment_summary.csv` for high-MAE slices,
   - `*_worst_rows.csv` for concrete failure examples.
4. Add targeted feature changes for those segments only.
5. Re-run CV and compare pooled MAE + insurer MAE + hotspot stability.

---

*Update this file whenever execution scripts, artifact paths, or evaluation workflow changes.*
