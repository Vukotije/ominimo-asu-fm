# Ominimo ASU — application context (for AI / human review)

Single source of truth for how this repository trains and scores **insurer price** models. Use it to reason about leakage, flag parity, and where code lives.

---

## Problem and metric

- **Targets:** `Insurer_A_price` … `Insurer_K_price` (11 insurers). Train only on rows where the insurer’s price is non-null.
- **Coverage:** Every row has `coverage` ∈ {`mtpl`, `limited_casco`, `casco`}.
- **Metric:** **MAE** (pooled as implemented in `summarize_fold_scores` in `scripts/train_baseline_utils.py`).
- **Models:** **CatBoostRegressor** only in the main pipeline. Either **11** models (one per insurer) or **33** with **`--split-by-coverage`** (insurer × coverage).

**Competition submission format** (columns, `;` separator, decimals): see **`task.md`**. This repo writes compliant files from **`scripts/predict_catboost_blocks.py`**.

---

## Data layout

| Path | Role |
|------|------|
| `data/block1.csv` | Training: features + all insurer prices. |
| `data/block2.csv` | Public leaderboard features + deductibles; predict all 11 prices. |
| `data/block3.csv` | Final eval block (same inference shape as block2). |

Block CSVs use **comma** separators. **Submission** CSVs use **`;` (semicolon)** — see `scripts/predict_catboost_blocks.py`.

### Prerequisites by script

| Script | Needs |
|--------|--------|
| **`train_catboost_baselines.py`** (grouped CV) | `data/block1.csv` and **`reports/tables/block1_grouped_cv_folds.csv`**. |
| **`train_catboost_final_models.py`** | `data/block1.csv` and default **`reports/tables/preprocessing_column_policy.csv`**. Fold CSV **only** if **`--early-stopping-fold`** is set. |
| **`predict_catboost_blocks.py`** | `data/block2.csv` and/or `data/block3.csv`, plus a **complete** directory under **`artifacts/models/<prefix>/`**. |
| **`build_validation_folds.py`** | `data/block1.csv` (writes fold table and related reports). |

**`load_training_frame_with_folds`** (`train_baseline_utils.py`) **inner-merges** block1 with the fold table on `quote_id`; rows missing from the fold CSV are dropped from CV training.

---

## Preprocessing (locked train ↔ inference)

**`scripts/eda_block1_common.py`** defines paths, derived columns, and policy-driven column handling.

- **`preprocessing_column_policy.csv`** (default under `reports/tables/`, copied into artifact dirs on final train): which columns are kept, sparse/review, dropped.
- **`apply_locked_preprocessing`** / **`load_locked_block`** align Block 1/2/3 after load.

---

## Feature variants — `scripts/train_baseline_utils.py`

CLI: **`--feature-variant`**. Specs live in **`FEATURE_VARIANT_SPECS`**.

**Primary engineered variant:** `engineered_v1_all_deductibles`

- Raw + derived columns from metadata (includes sparse/review for this variant).
- All **11** deductible columns.
- Every column starting with **`fe_`** after engineered groups run.

Default when no variant is set: `raw_derived_deductible_with_sparse`.

---

## Engineered features — `scripts/feature_engineering.py`

**`add_all_engineered_features(frame, exclude_groups=None)`** runs registered groups in order (see `FEATURE_GROUPS`), including for example:

- Cross-insurer deductible stats, deductible ratios/ranks, interactions, risk/vehicle/geo-style groups, nonlinear transforms, **`hard_insurer_targets`** (risk-tier / young-driver / geo features + **`fe_value_x_cov_risk`** vehicle-value × coverage interaction), **`hard_insurer_deductible_interactions`** (E/**H**/I/K deductibles × coverage / claim-free years / age / vehicle value, plus **`fe_ded_{letter}_available`** deductible-presence indicators), **global** `frequency_encoding` (`fe_*_freq` for model, maker, municipality, postal_code).

**Target encoding (not a registered group):**

- **`add_target_encoding(train, valid, …)`** — CV, per fold; appends **`fe_*_te`** to the feature list in **`train_catboost_baselines._train_one_fold`**.
- **`compute_target_encoding_state` / `apply_target_encoding_state`** — final train + inference; JSON-friendly maps; default columns in **`DEFAULT_TARGET_ENCODING_COLUMNS`**.
- **Final training** (`train_catboost_final_models.py`): **`_feature_columns_plus_te`** appends **`fe_<col>_te`** for each column in the persisted TE state so the CatBoost pool and bundle **`feature_columns`** match CV (see **`_train_slice_final`** return value **`model_fc`** saved into bundle JSON).

**Frequency parity (CV ↔ final ↔ predict):**

- **CV:** With **`--train-freq-from-train`**, baselines use **`add_all_engineered_features(..., exclude_groups=["frequency_encoding"])`** then **`add_frequency_encoding_from_train(train, valid)`** on each train/valid split.
- **Final train:** With **`--train-freq-from-train`**, **`compute_frequency_encoding_state`** on **full Block 1** (before per-insurer/`--train-limit` slices), then engineered features **without** global frequency, then **`apply_frequency_encoding_state`**. Writes **`artifacts/models/<prefix>/frequency_encoding_state.json`** and sets **`train_freq_from_train`** (+ optional **`frequency_encoding_state_file`**) in **`run_metadata.json`**.
- **Predict:** If **`run_metadata.json`** has **`train_freq_from_train`** and the state file exists, applies the same state; otherwise **global** frequency on the prediction frame (legacy bundles).

**Per-insurer TE column sets:** **`PER_INSURER_TE_COLUMNS`** maps insurer letter → tuple of column names; **`te_columns_for_insurer(insurer)`** returns that tuple or **`DEFAULT_TARGET_ENCODING_COLUMNS`**. Wired in **`train_catboost_baselines.py`** and **`train_catboost_final_models.py`**. **Current active entries:** **E** adds **`province`** to the defaults; **H** adds **`province`** and **`postal_code_urban_category`** (5-value coarse geo, safe for ~113 k rows); **I** and **K** both add **`province`** and **`vehicle_fuel_type`**. Set dict to `{}` to revert all insurers to defaults.

**Helpers:** `COVERAGE_TYPES`, `FREQUENCY_ENCODING_COLUMNS`, `params_for_insurer`, `log_target_for_insurer` (see below).

**Global statistics before CV folds (read carefully):** In **`train_catboost_baselines.py`**, **`add_all_engineered_features`** runs on the **full** training frame **before** the insurer × fold loop. Any group that uses **whole-frame** stats therefore sees validation-fold rows. Examples: **`frequency_encoding`** (unless you use **`--train-freq-from-train`**), and **`geo_compression`** (normalization uses full-column mean/std). Row-only features (e.g. cross-insurer deductible stats on a single row) do not add this effect. Treat grouped-CV MAE as **slightly optimistic** relative to a strictly fold-isolated FE pipeline unless you refactor those groups.

---

## CatBoost utilities — `scripts/train_baseline_utils.py`

| Piece | Role |
|-------|------|
| **`BASELINE_PARAMS` / `TUNED_PARAMS`** | Loss MAE; tuned preset uses more iterations, depth, early stopping rounds (meaningful when an eval set is used). |
| **`NAMED_PARAM_PRESETS`** | `baseline`, `tuned`. |
| **`PER_INSURER_OVERRIDES`** | Insurer letter → CatBoost param overrides (e.g. `depth`, `learning_rate`, `l2_leaf_reg`, `min_data_in_leaf`). Merged via **`params_for_insurer`** in **`train_single_fold_model`** (CV), **`train_full_insurer_model`**, and **`train_catboost_final_models.py`**. **Current entries:** **E**: `depth=10, lr=0.02, l2=3, min_data_in_leaf=15`; **H**: `depth=8, lr=0.02, l2=5, min_data_in_leaf=10` (shallower + stronger reg for ~113 k-row sparse insurer); **I**: `depth=10, lr=0.02, l2=3, min_data_in_leaf=10`; **K**: `depth=10, lr=0.02, l2=3, min_data_in_leaf=15`. Edit the dict in code to tune; `{}` disables all overrides. |
| **`PER_INSURER_LOG_TARGET`** | Insurer letter → `bool`. Overrides the global **`--log-target`** CLI flag for listed insurers; unlisted insurers fall back to the flag. Resolved via **`log_target_for_insurer(insurer, global_flag)`**, called in both **`train_catboost_baselines.py`** and **`train_catboost_final_models.py`**. **Current defaults:** **E: True**, **H: True**, **I: True**, **K: True** — log-target for all hard insurers (I has the highest tail density at 9.2 %; H benefits from reduced tail sensitivity on sparse data). Other insurers fall back to the `--log-target` CLI flag. Predict reads `log_target` from each bundle's JSON — no predict-side changes needed. |
| **`train_single_fold_model`** | One CV fold; optional **`log_target`**; **`insurer`** triggers per-insurer param merge. |
| **`train_catboost_on_frame`** | Final-style fit; optional eval + refit with best iteration. |
| **`train_full_insurer_model`** | Legacy single-model-per-insurer path on a frame (used in final script when neither TE nor early-stopping-fold path applies). |
| **`save_model_bundle` / `load_model_bundle`** | `insurer_X.cbm` + `insurer_X.json`, or **`insurer_X_<coverage>.cbm`** when coverage-split. |
| **`load_training_frame_with_folds`** | Block 1 + fold ids from **`block1_grouped_cv_folds.csv`**. |
| **`load_final_training_frame`** | Block 1 for final training script. |

**Artifacts root:** `artifacts/models/<output_prefix>/`  
**Default submissions dir:** `submissions/` (`train_baseline_utils.DEFAULT_SUBMISSIONS_DIR`)

---

## What each entrypoint produces (do not confuse these)

| Entrypoint | Outputs | Produces `.cbm` / submission CSV? |
|------------|---------|-----------------------------------|
| **`train_catboost_baselines.py`** | `reports/tables/<prefix>_fold_scores.csv` (includes **`best_iteration`** per row when CatBoost reports it), `_summary.csv` (adds **`mean_best_iteration`** per insurer + OVERALL), `_oof_predictions.csv`, `reports/<prefix>.md`, coverage JSON | **No** — CV / MAE only. |
| **`train_catboost_final_models.py`** | `artifacts/models/<prefix>/` (models + `run_metadata.json` + policy copy + optional `frequency_encoding_state.json`), `reports/tables/<prefix>_training_summary.csv`, `reports/<prefix>_models.md` | **Yes** |
| **`predict_catboost_blocks.py`** | `submissions/<block>_<prefix>.csv`, optional summary JSON/MD in submissions dir | **Submission CSV** (not training). |

**Rule:** Block 2 / Block 3 files for the platform require **final train** then **predict**. CV baselines alone cannot drive **`predict_catboost_blocks.py`**.

---

## Grouped CV — `scripts/train_catboost_baselines.py`

- **Fold table:** `reports/tables/block1_grouped_cv_folds.csv` (generate with **`scripts/build_validation_folds.py`** if missing).
- **Split mode:** `grouped` (default) vs `random_rows` (leakage demo only).

**Notable flags:**

| Flag | Purpose |
|------|---------|
| `--insurers` | Subset, e.g. `E,F,I,K` for smoke on “heavy” insurers. |
| `--feature-variant` | e.g. `engineered_v1_all_deductibles`. |
| `--params-preset` | `baseline` or `tuned`. |
| `--target-encoding` | Per-fold TE; columns from **`te_columns_for_insurer(insurer)`** (see **`PER_INSURER_TE_COLUMNS`**). |
| `--te-smoothing` | TE smoothing for **`add_target_encoding`** (default **20**). |
| `--train-freq-from-train` | Train-fold-only frequency (excludes global frequency group when loading FE). |
| `--split-by-coverage` | Separate model per insurer × coverage; `coverage` dropped from features in each slice. |
| `--log-target` | log1p train / expm1 predict on validation predictions. Acts as the **global default**; per-insurer overrides in **`PER_INSURER_LOG_TARGET`** take precedence when non-empty (resolved via **`log_target_for_insurer`**). |
| `--train-limit` / `--valid-limit` | Caps per slice/fold (smoke). |
| `--folds` | e.g. `0` or `all`. |
| `--iterations` | CatBoost iterations override. |

**Outputs:** `reports/tables/<prefix>_fold_scores.csv`, `_summary.csv`, `_oof_predictions.csv`, `reports/<prefix>.md`, coverage JSON.  
**`best_iteration`:** After each **`train_single_fold_model`** fit, **`get_best_iteration()`** is stored on each fold row. With **`--split-by-coverage`**, the fold row uses the **median** of the three coverage models’ best iterations for that insurer×fold.

---

## Final training — `scripts/train_catboost_final_models.py`

Mirrors strong CV settings when flags match.

| Flag | Purpose |
|------|--------|
| `--insurers` | Subset training. |
| `--feature-variant`, `--params-preset`, `--iterations` | Same idea as CV. |
| `--split-by-coverage` | Up to 33 bundles. |
| `--target-encoding` | TE on each training slice; state in bundle JSON; **`fe_*_te`** included in bundle **`feature_columns`** via **`_feature_columns_plus_te`**. |
| `--log-target` | Global default stored in `run_metadata.json`; **per-bundle** `log_target` is resolved via **`log_target_for_insurer`** and saved in each bundle JSON (predict reads it from there). |
| `--train-freq-from-train` | Block-1 frequency state file + metadata (see above). |
| `--early-stopping-fold K` | Requires fold CSV merged onto frame; holdout fold for early stopping then refit. |
| `--train-limit` | Smoke cap **per insurer×coverage** slice (does not change frequency denominator when train-freq is on). |
| `--te-smoothing` | TE smoothing (default **20**). |

Writes **`run_metadata.json`**, **`preprocessing_column_policy.csv`** in the artifact dir, model bundles, training summary under `reports/tables/`, and prints a one-line **parity reminder** (booleans) after saving metadata.

**Wall time:** **`--split-by-coverage`** trains **33** models; **`tuned`** preset uses large **`iterations`** unless overridden. Use **`--train-limit`** and **`--iterations`** for smoke runs on remote hosts.

---

## Inference — `scripts/predict_catboost_blocks.py`

- **`--output-prefix`** resolves **`artifacts/models/<prefix>/`** via **`artifact_dir_for_prefix`**, or pass **`--artifact-dir`** explicitly.
- Reads **`run_metadata.json`** when present for `uses_engineered`, `split_by_coverage`, `log_target` (global default), **`train_freq_from_train`**, and frequency state file path. **Per-bundle** `log_target` is read from each bundle's JSON and takes precedence over the global default — this is how per-insurer log target works without predict-side changes.  
  **Important:** If **`split_by_coverage`** is **true** in training but **`run_metadata.json`** is missing, predict defaults to the **11-model** layout and looks for **`insurer_A.json`** — which will **fail** for coverage-split artifacts (**`insurer_A_mtpl.json`**, etc.). Ship the **whole** artifact directory including **`run_metadata.json`**.
- **Coverage split:** routes rows to `insurer_X_<coverage>` bundles; applies each bundle’s **`target_encoding_state`**; optional legacy `insurer_X` fallback.
- **Output:** **`submissions/<block>_<prefix>.csv`** with **`sep=';'`** (file name = block name + underscore + **same prefix** as training / `--output-prefix`).

**Default CLI:** `--blocks block2,block3` — pass **`--blocks block2`** only if you only need the public leaderboard file.

---

## Block 2 / Block 3 submission workflow (minimal)

Run from **repository root** (the directory that contains **`scripts/`** and **`data/`** — not a random **`/workspace`** unless the repo is checked out there).

**1. (Once) grouped CV folds** — if you run baselines or `--early-stopping-fold`:

```bash
python3 scripts/build_validation_folds.py
```

**2. (Optional) CV for MAE** — `train_catboost_baselines.py` with your flags; read **`reports/tables/<prefix>_summary.csv`**.

**3. Final models** — must match what you want at inference (variant, coverage split, TE, freq, log target):

```bash
python3 scripts/train_catboost_final_models.py \
  --output-prefix MY_PREFIX \
  --feature-variant engineered_v1_all_deductibles \
  --params-preset tuned \
  --split-by-coverage \
  --target-encoding \
  --train-freq-from-train \
  --log-target \
  --iterations 500
```

**4. Predict** — same prefix or explicit artifact dir:

```bash
python3 scripts/predict_catboost_blocks.py --blocks block2 --output-prefix MY_PREFIX
```

**5. Upload** **`submissions/block2_MY_PREFIX.csv`**.

**6. (Optional)** Round price columns to two decimals for strict display / platform checks:

```bash
python3 scripts/format_submission_csv_decimals.py \
  submissions/block2_MY_PREFIX.csv \
  -o submissions/block2_MY_PREFIX_2dp.csv
```

**Shell:** Do not leave a trailing **`\`** after the last argument (bash will wait on **`>`** for a continued line). **`\` must be the last character on the line** for line continuation; no space after it.

**Download from SSH:** Run **`scp`** from your **laptop** (with **`-P <port>`** and **`-i ~/.ssh/...`** if needed), not from inside the rented instance, unless that instance has an authorized key for the target host.

---

## CV ↔ final ↔ predict — flag parity (checklist)

| Contract | CV | Final | Inference |
|----------|-----|-------|-----------|
| Engineered variant | `--feature-variant` | Same | `uses_engineered` + same FE / freq path |
| Coverage split | `--split-by-coverage` | Same | `split_by_coverage` in **`run_metadata.json`** |
| Target encoding | `--target-encoding` | Same | Bundle **`feature_columns`** includes **`fe_*_te`** + TE JSON |
| Log target | `--log-target` (global default) + **`PER_INSURER_LOG_TARGET`** overrides | Same resolution via **`log_target_for_insurer`** | Per-bundle `log_target` in bundle JSON (predict already reads per-bundle) |
| Train-only frequency | `--train-freq-from-train` | `--train-freq-from-train` | State file + `train_freq_from_train` |
| Tree budget | `--iterations` (+ CV early stopping) | `--iterations` / `--early-stopping-fold` | Baked into `.cbm` |
| TE smoothing | **`--te-smoothing`** (default **20**) | **`--te-smoothing`** | Encoded in saved maps |

---

## Reference smoke command (team baseline)

Heavy-insurer subset **E, H, I, K**, fold **0**, engineered + tuned preset + TE + coverage split + train-only frequency, with fixed row caps and iterations:

```bash
cd ~/ominimo-asu-fm   # repository root on your machine

python3 scripts/train_catboost_baselines.py \
  --feature-variant engineered_v1_all_deductibles \
  --params-preset tuned \
  --target-encoding \
  --split-by-coverage \
  --train-freq-from-train \
  --train-limit 20000 --valid-limit 5000 --iterations 100 \
  --folds 0 \
  --insurers E,H,I,K \
  --output-prefix smoke_heavy_EHik
```

Compare runs by contrasting `reports/tables/<prefix>_summary.csv` (and related tables) across different `--output-prefix` / `--insurers` choices.

**Run from repo root** so `scripts/` imports resolve (or set **`PYTHONPATH`**). Most training scripts use a **`try` / `except ModuleNotFoundError`** dual import; **`build_validation_folds.py`** imports **`eda_block1_common`** without the **`scripts.`** fallback — running **`python3 scripts/build_validation_folds.py`** from repo root still works because Python puts the **`scripts/`** directory on **`sys.path`**.

---

## Artifact sanity checks

- **Coverage-split final run:** expect **33** **`insurer_*_*.cbm`** files under one prefix directory, plus **`run_metadata.json`** with **`"split_by_coverage": true`**.
- **Non–coverage-split:** **11** **`insurer_*.cbm`**, **`insurer_X.json`** (no coverage suffix).
- **Regenerate predict** after retraining if submission CSV **mtime** is older than the artifact directory you intend to ship.

---

## Other scripts (secondary)

- `scripts/run_fe_ablation.py`, `scripts/run_feature_variant_matrix.py` — ablations / variant grids.
- `scripts/build_validation_folds.py` / `scripts/validation_utils.py` — fold construction utilities.
- `scripts/format_submission_csv_decimals.py` — round insurer price columns to **2** decimal places (`;` CSV in/out).
- `scripts/ensemble_submissions.py` — mean of two submission CSVs (same `quote_id` order) → new `;` CSV.

---

## Dependencies and repo hygiene

- **`pip install -r requirements.txt`** — includes **CatBoost**, pandas, numpy (see **`requirements.txt`** for bounds).
- **`.gitignore`** typically excludes **`data/`**, **`reports/tables/`**, **`artifacts/`**, **`submissions/`** — fresh clones may need fold regeneration, data copy, and retraining; do not assume these paths are in git.
- Trained **`.cbm`** files and submission CSVs are **not** treated as mandatory git artifacts; reproduce via **`train_catboost_final_models.py`** + **`predict_catboost_blocks.py`**.

---

## Known caveats for reviewers

1. **Final TE vs CV TE:** Final TE state is fit on the **full** training slice per bundle (not fold-wise); small mismatch vs per-fold CV TE is expected. **`fe_*_te`** columns are included in the model feature list in both paths (final via **`_feature_columns_plus_te`**).
2. **`train_catboost_baselines.py`** writes **`best_iteration`** on each row of **`*_fold_scores.csv`** and **`mean_best_iteration`** in **`*_summary.csv`** (see Grouped CV section). Other callers of **`build_fold_score_row`** may omit iterations (NaN). Final alignment still benefits from **`--early-stopping-fold`** or choosing **`--iterations`** from CV medians.
3. **Hosts:** Paths like **`/workspace`** vs **`~/ominimo-asu-fm`** differ by provider; **`python3 scripts/...`** must be run with cwd = actual repo root, or pass absolute script paths that exist on that machine.
4. **Early stopping + TE in final:** When both apply, tree fitting on the holdout uses TE from train-only state; final refit uses **`st_full`** on all rows — holdout targets influence full-data TE maps for the shipped model (standard full-refit tradeoff vs strict fold purity).
5. **`--log-target`** is the **global default**. Per-insurer overrides are supported via **`PER_INSURER_LOG_TARGET`** in **`train_baseline_utils.py`** (resolved by **`log_target_for_insurer`**). **Current:** **E: True, H: True, I: True, K: True** — all hard insurers use log1p/expm1 regardless of the global flag. Predict reads `log_target` from each bundle's JSON, so no inference changes are needed.
6. **H is a sparse insurer** (~113 k training rows, 79 % price missingness in block1). **`PER_INSURER_OVERRIDES`** gives H shallower trees (`depth=8`) and stronger regularisation (`l2_leaf_reg=5`, `min_data_in_leaf=10`) than E/I/K. **`hard_insurer_targets`** and **`hard_insurer_deductible_interactions`** now include H; the latter adds **`fe_ded_{letter}_available`**, **`fe_ded_{letter}_x_value`**, **`fe_ded_{letter}_x_power`**, **`fe_ded_{letter}_x_vage`**, and **`fe_ded_{letter}_x_value_x_cov`** (three-way deductible × value × coverage) for all hard insurers, plus **`fe_province_x_coverage`** (province × coverage ordinal interaction).

---

*Update this file in the same commit as pipeline or contract changes.*
