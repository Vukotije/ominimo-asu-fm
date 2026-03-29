# Insurance Market Reverse Engineering

## Hackathon

This project was prepared for **[MATF Data Science Hackathon 2026](https://www.matf.bg.ac.rs/matf-data-science-hackathon-2026-spoj-akademskog-znanja-i-savremene-industrije/)**, hosted by the Faculty of Mathematics, University of Belgrade, with the Student Union of Mathematicians (SUMA) and industry partner **Ominimo Insurance**. The event focuses on real-world data science and machine learning in insurance; the challenge track we address here is titled **Insurance Market Reverse Engineering**.

---

## Summary

This repository contains our solution for that track: predictive models that approximate how eleven competing insurers price car insurance quotes from shared customer and vehicle profiles, plus exploratory analysis and reporting that support strategic interpretation.

The competition evaluates predictions with **Mean Absolute Error (MAE)** on quoted premiums. Missing competitor prices indicate a declined quote and must not be treated as zero.

---

## Objectives

1. **Modeling** — Predict `Insurer_A_price` through `Insurer_K_price` for held-out profiles where only features and deductibles are known.
2. **Insight** — Use the data and model behavior to reason about segment-level pricing, quote patterns, and market positioning (see generated reports and challenge brief in `task.md`).

---

## Requirements

- **Python** 3.10 or newer recommended.
- **Dependencies** are listed in `requirements.txt` (NumPy, Pandas, Matplotlib, Seaborn, CatBoost).

---

## Setup

From the repository root, create a virtual environment and install packages:

```bash
python setup_env.py
```

Activate the environment:

- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source venv/bin/activate`

---

## Data layout

Place the three competition CSV files under `data/`:

| File | Role |
|------|------|
| `data/block1.csv` | Training: features, deductibles, and observed prices |
| `data/block2.csv` | Public test: features and deductibles only |
| `data/block3.csv` | Private test: features and deductibles only |

Scripts assume these paths; see `scripts/eda_block1_common.py` for the canonical layout.

---

## Repository overview

| Path | Purpose |
|------|---------|
| `task.md` | Official challenge description and rules |
| `AGENT.md` | Detailed project notes: preprocessing contract, EDA summary, modeling caveats |
| `reports/` | Markdown summaries, tables, and figures produced by analysis scripts |
| `scripts/` | Preprocessing, EDA, feature engineering, training, and prediction |
| `run_all.py` | Runs the main Block 1 EDA entry points in order |

---

## Typical workflows

### Exploratory analysis and preprocessing

Regenerate core Block 1 EDA outputs (from repo root; uses `venv` if present):

```bash
python run_all.py
```

Other useful entry points (run from `scripts/` with the project interpreter, or ensure `scripts` is on `PYTHONPATH`):

```bash
cd scripts
python lock_preprocessing.py
python eda_block1_duplicates.py
python eda_block1_correlations.py
python eda_block1_feature_combinations.py
```

### Training and submission (CatBoost)

Final models are trained on the full prepared training frame; utilities live in `scripts/train_baseline_utils.py` and `scripts/feature_engineering.py`.

Train (example defaults; see `--help` on each script):

```bash
cd scripts
python train_catboost_final_models.py
```

Generate predictions for Block 2 and Block 3:

```bash
python predict_catboost_blocks.py
```

By default, trained CatBoost bundles are written under `artifacts/models/<output-prefix>/`, and submission CSVs under `submissions/` (see `scripts/train_baseline_utils.py` for paths and the `--output-prefix` / `--artifact-dir` / `--output-dir` overrides).

Additional scripts in `scripts/` support baseline experiments, validation folds, feature ablations, and export of requested tabular results for presentations.

---

## Design principles

- **`quote_id`** is an identifier only and is not used as a model feature.
- **Missing prices** are “no quote,” not zero; targets and metrics must respect that.
- **Preprocessing** is aligned across all blocks; a locked column policy is produced for reproducibility (see `reports/preprocessing_contract.md` when generated).
- **Duplicate and near-duplicate profiles** in Block 1 require careful validation design; see `reports/block1_duplicates.md` and `AGENT.md`.

---

## Further reading

- Challenge wording and feature glossary: **`task.md`**
- Maintainer-oriented context, script index, and open questions: **`AGENT.md`**
- Key quantitative summaries and figures: **`reports/`**

---

## Acknowledgement

The dataset and challenge specification come from the **MATF Data Science Hackathon 2026** organizers and sponsors. Official information about the event is published on the [Faculty of Mathematics announcement page](https://www.matf.bg.ac.rs/matf-data-science-hackathon-2026-spoj-akademskog-znanja-i-savremene-industrije/). This repository implements our team’s analysis and modeling pipeline on top of that specification.
