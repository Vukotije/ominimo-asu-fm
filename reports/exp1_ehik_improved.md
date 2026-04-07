# CatBoost (engineered_v1_all_deductibles)

## Setup

- Model family: `CatBoostRegressor`
- One separate model per insurer
- Validation: grouped 5-fold CV from `reports/tables/block1_grouped_cv_folds.csv`
- Parameters: `{"allow_writing_files": false, "depth": 8, "early_stopping_rounds": 100, "eval_metric": "MAE", "iterations": 500, "l2_leaf_reg": 3, "learning_rate": 0.03, "loss_function": "MAE", "random_seed": 42, "verbose": false}`

## Scope

- Split mode: `grouped`
- Feature variant: `engineered_v1_all_deductibles`
- Params preset: `tuned`
- Insurers: `E, H, I, K`
- Folds: `0`
- Train row cap per insurer-fold: `20000`
- Validation row cap per insurer-fold: `5000`
- Output prefix: `exp1_ehik_improved`
- Split by coverage: `True`
- Log target: `True`
- Target encoding: `True`
- Train freq from train fold: `True`
- Per-insurer overrides: `['E', 'H', 'I', 'K']`
- TE smoothing: `20.0`

## Results

- Pooled grouped-CV MAE: `14.510299`
- Easiest insurer by mean MAE: `H` at `8.302438`
- Hardest insurer by mean MAE: `E` at `19.225415`

## OOF Coverage

- Expected scored insurer-row pairs: `56403`
- Actual OOF prediction rows: `56403`
- Duplicate quote/insurer prediction pairs: `0`
- Coverage matches expectation: `True`

## Notes

- This is the first simple grouped-CV baseline and is meant to establish a trustworthy benchmark rather than a tuned final model.
- Review-band sparse columns remain included because the locked preprocessing contract keeps them for baseline v1.
- Exact duplicate dropping was not applied in this first baseline.
