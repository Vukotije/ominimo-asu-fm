# Insurance price prediction — approach (for external review)

This document describes **exactly** how this repository models quoted prices for **11 insurers (A–K)** on Block 1 data, how features are built, and how validation works. Please critique assumptions, leakage risks, and suggest improvements.

---

## Problem framing

- **Input:** Customer/vehicle/geo features + per-insurer deductibles; each row has a `coverage` type (`mtpl`, `limited_casco`, `casco`).
- **Targets:** `Insurer_X_price` for X ∈ {A,…,K}. Missing price = that insurer did not quote; each insurer’s model is trained **only on rows where that insurer’s price is non-null**.
- **Goal:** Minimize **MAE** on held-out data (and ultimately on Block 2/3 leaderboards).
- **Architecture:** **11 separate CatBoost regressors** (one per insurer), not a single multi-output model.

---

## Preprocessing (baseline)

Implemented mainly in `scripts/eda_block1_common.py` (friend’s pipeline — treat as source of truth):

- Date parsing, yes/no normalization.
- **Derived columns** (examples): `contractor_age`, `vehicle_age_from_dates`, `days_since_inspection_report`, `days_to_inspection_expiry`.
- A **column policy** CSV (`preprocessing_column_policy.csv`) decides which raw columns are kept, which are “review/sparse”, and what gets dropped.
- Training loads Block 1 through **locked preprocessing** so train/inference stay consistent.

---

## Feature variants (`scripts/train_baseline_utils.py`)

Feature sets are selected by `--feature-variant`. The main variant in use is:

### `engineered_v1_all_deductibles`

- **Raw features:** All `kept_raw_feature_columns` from metadata **except** columns flagged as sparse/review *unless* the variant allows sparse (this variant **allows** sparse columns).
- **Derived:** All `kept_derived_columns`.
- **Deductibles:** **All 11** columns `Insurer_A_deductible` … `Insurer_K_deductible` (not only the target insurer’s deductible).
- **Engineered:** Every column whose name starts with `fe_` after running feature engineering (see below).

Other variants exist for ablations (e.g. no sparse columns, no all-deductibles); see `FEATURE_VARIANT_SPECS` in `train_baseline_utils.py`.

---

## Engineered features (`scripts/feature_engineering.py`)

`add_all_engineered_features(frame)` applies **registered groups in order**. Each group is a function that appends columns. Current groups:

| Group | Role |
|-------|------|
| `cross_deductible` | Mean/std/min/max/spread of all quoted deductibles; counts of quoted/nonzero/zero deductibles. |
| `deductible_ratios` | Per-insurer deductible / row mean; per-insurer rank among deductibles; CV of deductibles across market. |
| `interactions` | Payment yearly flag and interactions; `coverage` ordinal (0/1/2) × age, claim years, value, power; age×claim_years, power×age, value×age, etc. |
| `hard_insurer_targets` | Segments motivated by high-error insurers (young+new driver flags, claim-free per driving year, age/claim “risk tier”, young×power, new-driver×value, geo amenity sum/max). |
| `risk_scores` | Penalized/new driver flags, capped claim years, young/senior, driving experience proxy, young high power. |
| `vehicle_derived` | Depreciated value, power/weight, value/power, mileage per vehicle year, engine/cylinder, volume proxy, weight surplus, fuel flags. |
| `profile_admin` | Ownership duration / vehicle age, negative claim years flag, inspection overdue, days between first vs country registration, count of missing “review” postal house-ratio columns. |
| `nonlinear_transforms` | log(value), log(power), power², age², binned age/claim years, log(mileage). |
| `geo_compression` | Normalized mean of postal “within_*km” proximity features → `fe_geo_urbanization_score`; log crime, address density, distance to border. |
| `frequency_encoding` | Row-frequency encoding for `vehicle_model`, `vehicle_maker`, `municipality`, `postal_code`. |

**Not auto-applied in the pipeline:** `add_target_encoding(...)` — it is designed for **per-fold** use in training only (see below).

**Important:** Engineered features are **global** (same columns for every insurer). The model learns insurer-specific use via separate models and tree splits.

---

## Model algorithm

- **CatBoostRegressor** for each insurer.
- **Loss / metric:** `MAE` (both `loss_function` and `eval_metric`).
- **Presets** (`NAMED_PARAM_PRESETS` in `train_baseline_utils.py`):
  - `baseline`: shallower, fewer iterations, higher learning rate.
  - `tuned`: e.g. depth 8, lr 0.03, 1500 iterations, L2 leaf reg, early stopping on validation (in CV).
- **Categorical handling:** CatBoost pools mark categorical columns from metadata / dtypes (see `build_train_valid_pools` in `train_baseline_utils.py`).
- **Optional:** `--log-target` in **CV script only** trains on `log1p(price)` and predicts with `expm1` (not the default).

---

## Validation strategy (`scripts/train_catboost_baselines.py`)

- **Default:** **Grouped 5-fold CV** using `reports/tables/block1_grouped_cv_folds.csv`.
- Folds are assigned by **profile hash** (same raw profile never split across train/val in the same fold), built by `scripts/build_validation_folds.py` / `validation_utils.py`.
- For each insurer, each fold: train on all other folds, validate on the held-out fold; **MAE** computed on validation rows where that insurer quoted.
- **Pooled MAE** in summaries is a row-weighted average across insurers (see `summarize_fold_scores`).
- **Diagnostics:** `--split-mode random_rows` exists to ignore grouping (leakage diagnostic only; not for real scores).

### Optional CV flags (same script)

| Flag | Behavior |
|------|----------|
| `--target-encoding` | After train/valid split, **per fold**, smoothed target encoding for `vehicle_model`, `vehicle_maker`, `municipality` → columns `fe_*_te` added to that fold’s feature list only. |
| `--split-by-coverage` | For each insurer × fold, train **three** models (mtpl / limited_casco / casco): filter rows by `coverage`, **drop `coverage` from the feature list** for those sub-models, concatenate validation predictions for scoring. So **up to 33 “logical” models per fold** (11×3). |
| `--train-limit` / `--valid-limit` | Cap rows **per insurer-fold** (or per sub-model when split-by-coverage) for smoke tests. |
| `--iterations` | Overrides preset iterations. |
| `--log-target` | Log-transform target as described above. |

---

## Training final models for submission (`scripts/train_catboost_final_models.py`)

- Trains **one CatBoost model per insurer** on **all** Block 1 rows where that insurer quoted (optional `--train-limit` for smoke).
- Saves under `artifacts/final_models/<output_prefix>/` (see `artifact_dir_for_prefix`).
- Writes `run_metadata.json` including feature variant and whether engineered features were used.
- **Does not currently implement:** `--split-by-coverage`, `--target-encoding`, or `--log-target`. So the **best CV setup (coverage-split + target encoding) is not automatically mirrored in final training** unless extended in code.

---

## Inference (`scripts/predict_catboost_blocks.py`)

- Loads saved models + metadata.
- If metadata says engineered features were used, runs `add_all_engineered_features` on Block 2/3 **before** prediction.
- **Does not currently implement:** per-coverage model routing (because final training saves one model per insurer).

---

## Outputs and how to read CV results

- `reports/tables/<prefix>_summary.csv` — per-insurer MAE and `OVERALL` pooled MAE.
- `reports/tables/<prefix>_fold_scores.csv` — per fold × insurer detail.
- `reports/tables/<prefix>_oof_predictions.csv` — out-of-fold predictions for analysis.
- `reports/<prefix>.md` — run configuration summary.

---

## Known gaps / questions for reviewer

1. **CV vs production mismatch:** If CV uses `--split-by-coverage` (and/or `--target-encoding`), **final training and prediction do not yet match** that design. Is the recommended fix: save 33 models + route by `coverage` at predict time, or blend approaches?
2. **Target encoding at inference:** Fold-based TE requires either storing encoding maps per model/fold or switching to **regularized / Bayesian target encoding** with a single mapping fit on full data (leakage tradeoff).
3. **Using other insurers’ prices as features:** Prices are targets, not inputs; we use deductibles and engineered cross-insurer deductible stats. Would a **residual or stacking** stage using OOF predictions from other insurers be worth leakage analysis?
4. **Heavy tails (e.g. insurer E):** Young drivers with `claim_free_years == 0` show very high price variance. Are **quantile loss**, **two-part models**, or **segment-specific** models preferable to more tree depth?
5. **Frequency encoding:** Uses full-frame counts; for strict CV purity, could be recomputed on train only per fold (usually minor leakage for row frequencies).

---

## File map (quick reference)

| Piece | Script(s) |
|-------|-----------|
| Preprocess + load Block 1 | `eda_block1_common.py` |
| Feature groups | `feature_engineering.py` |
| Feature column list + CatBoost train helpers | `train_baseline_utils.py` |
| Grouped CV + flags (TE, coverage split, log target) | `train_catboost_baselines.py` |
| Full-data training | `train_catboost_final_models.py` |
| Block 2/3 predictions | `predict_catboost_blocks.py` |
| Fold table generation | `build_validation_folds.py`, `validation_utils.py` |

---

## Representative CV command (current best-practice in repo)

```bash
python3 scripts/train_catboost_baselines.py \
  --feature-variant engineered_v1_all_deductibles \
  --params-preset tuned \
  --target-encoding \
  --split-by-coverage \
  --output-prefix <prefix>
```

(Smoke: add `--folds 0`, `--train-limit`, `--valid-limit`, `--iterations 500`.)

---

*Document generated for handoff review. Update this file if the pipeline changes.*
