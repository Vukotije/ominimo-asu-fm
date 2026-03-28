#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

try:
    from eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from train_baseline_utils import (
        BASELINE_PARAMS,
        baseline_feature_columns,
        build_fold_score_row,
        build_oof_rows,
        insurer_target_column,
        load_training_frame_with_folds,
        summarize_fold_scores,
        train_single_fold_model,
        verify_oof_coverage,
        write_baseline_markdown,
    )
    from validation_utils import DEFAULT_RANDOM_SEED
except ModuleNotFoundError:
    from scripts.eda_block1_common import REPORTS_DIR, TABLES_DIR, ensure_output_dirs
    from scripts.train_baseline_utils import (
        BASELINE_PARAMS,
        baseline_feature_columns,
        build_fold_score_row,
        build_oof_rows,
        insurer_target_column,
        load_training_frame_with_folds,
        summarize_fold_scores,
        train_single_fold_model,
        verify_oof_coverage,
        write_baseline_markdown,
    )
    from scripts.validation_utils import DEFAULT_RANDOM_SEED


INSURERS = list("ABCDEFGHIJK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train grouped-CV CatBoost baselines.")
    parser.add_argument(
        "--split-mode",
        default="grouped",
        choices=["grouped", "random_rows"],
        help="Validation split mode. Use random_rows only for leakage diagnostics.",
    )
    parser.add_argument("--insurers", default=",".join(INSURERS), help="Comma-separated insurers, e.g. A,B,C")
    parser.add_argument("--folds", default="all", help="Comma-separated fold ids, e.g. 0,1, or 'all'")
    parser.add_argument("--train-limit", type=int, default=None, help="Optional max training rows per insurer-fold.")
    parser.add_argument("--valid-limit", type=int, default=None, help="Optional max validation rows per insurer-fold.")
    parser.add_argument("--iterations", type=int, default=None, help="Optional CatBoost iterations override.")
    parser.add_argument("--output-prefix", default=None, help="Artifact prefix. Defaults to catboost_baseline or catboost_smoke.")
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


def build_random_row_fold_assignments(frame: pd.DataFrame, n_folds: int) -> pd.Series:
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    order = rng.permutation(len(frame))
    fold_ids = np.arange(len(frame), dtype=np.int64) % n_folds
    assigned = np.empty(len(frame), dtype=np.int64)
    assigned[order] = fold_ids
    return pd.Series(assigned, index=frame.index, name="fold_id")


def default_output_prefix(
    args: argparse.Namespace,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    all_fold_ids: list[int],
) -> str:
    is_full_run = (
        args.split_mode == "grouped"
        and selected_insurers == INSURERS
        and selected_fold_ids == all_fold_ids
        and args.train_limit is None
        and args.valid_limit is None
        and args.iterations is None
    )
    return "catboost_baseline" if is_full_run else "catboost_smoke"


def train_all_insurers(
    frame: pd.DataFrame,
    metadata: dict,
    selected_insurers: list[str],
    selected_fold_ids: list[int],
    train_limit: int | None = None,
    valid_limit: int | None = None,
    params: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    params = {**BASELINE_PARAMS, **(params or {})}
    validation_scope_frame = frame.loc[frame["fold_id"].isin(selected_fold_ids)].copy()

    fold_score_rows: list[dict] = []
    oof_frames: list[pd.DataFrame] = []

    for insurer in selected_insurers:
        target_column = insurer_target_column(insurer)
        deductible_column = f"Insurer_{insurer}_deductible"
        feature_columns = baseline_feature_columns(metadata, insurer)
        insurer_frame = frame.loc[
            frame[target_column].notna(),
            ["quote_id", "fold_id", target_column, *feature_columns],
        ].copy()

        for fold_id in selected_fold_ids:
            train_frame = insurer_frame.loc[insurer_frame["fold_id"] != fold_id]
            valid_frame = insurer_frame.loc[insurer_frame["fold_id"] == fold_id]
            if train_limit is not None:
                train_frame = train_frame.head(train_limit).copy()
            if valid_limit is not None:
                valid_frame = valid_frame.head(valid_limit).copy()
            print(
                f"Training insurer={insurer} fold={fold_id} train_rows={len(train_frame)} valid_rows={len(valid_frame)}",
                flush=True,
            )
            _, predictions, _ = train_single_fold_model(
                train_frame=train_frame,
                valid_frame=valid_frame,
                feature_columns=feature_columns,
                target_column=target_column,
                params=params,
            )
            fold_score_rows.append(
                build_fold_score_row(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_frame,
                    target_column=target_column,
                    predictions=predictions,
                )
            )
            oof_frames.append(
                build_oof_rows(
                    insurer=insurer,
                    fold_id=int(fold_id),
                    valid_frame=valid_frame,
                    target_column=target_column,
                    deductible_column=deductible_column,
                    predictions=predictions,
                )
            )

    fold_scores = pd.DataFrame(fold_score_rows).sort_values(["fold_id", "insurer"]).reset_index(drop=True)
    oof_predictions = pd.concat(oof_frames, ignore_index=True).sort_values(["insurer", "quote_id"]).reset_index(drop=True)
    return fold_scores, oof_predictions, validation_scope_frame


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    frame, metadata, _ = load_training_frame_with_folds()
    if args.split_mode == "random_rows":
        frame = frame.copy()
        frame["fold_id"] = build_random_row_fold_assignments(frame, n_folds=5)
    all_fold_ids = sorted(frame["fold_id"].unique())
    selected_insurers = parse_insurers(args.insurers)
    selected_fold_ids = parse_fold_ids(args.folds, all_fold_ids)
    params = dict(BASELINE_PARAMS)
    if args.iterations is not None:
        params["iterations"] = args.iterations

    output_prefix = args.output_prefix or default_output_prefix(args, selected_insurers, selected_fold_ids, all_fold_ids)
    fold_scores, oof_predictions, selected_frame = train_all_insurers(
        frame=frame,
        metadata=metadata,
        selected_insurers=selected_insurers,
        selected_fold_ids=selected_fold_ids,
        train_limit=args.train_limit,
        valid_limit=args.valid_limit,
        params=params,
    )

    summary = summarize_fold_scores(fold_scores)
    coverage = verify_oof_coverage(
        oof_predictions,
        selected_frame,
        expected_rows=int(fold_scores["n_scored_rows"].sum()),
    )

    fold_scores_path = TABLES_DIR / f"{output_prefix}_fold_scores.csv"
    summary_path = TABLES_DIR / f"{output_prefix}_summary.csv"
    oof_path = TABLES_DIR / f"{output_prefix}_oof_predictions.csv"
    coverage_path = TABLES_DIR / f"{output_prefix}_coverage_check.json"
    report_path = REPORTS_DIR / f"{output_prefix}.md"

    fold_scores.to_csv(fold_scores_path, index=False)
    summary.to_csv(summary_path, index=False)
    oof_predictions.to_csv(oof_path, index=False)
    coverage_path.write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    scope_lines = [
        f"- Split mode: `{args.split_mode}`",
        f"- Insurers: `{', '.join(selected_insurers)}`",
        f"- Folds: `{', '.join(str(fold_id) for fold_id in selected_fold_ids)}`",
        f"- Train row cap per insurer-fold: `{args.train_limit}`",
        f"- Validation row cap per insurer-fold: `{args.valid_limit}`",
        f"- Output prefix: `{output_prefix}`",
    ]
    if args.split_mode == "random_rows":
        scope_lines.append("- Warning: `random_rows` ignores profile-group leakage and is for diagnostics only.")
    write_baseline_markdown(
        summary,
        coverage,
        params,
        report_path,
        run_label="CatBoost Baseline" if output_prefix == "catboost_baseline" else "CatBoost Smoke Run",
        scope_lines=scope_lines,
        validation_label=(
            "grouped 5-fold CV from `reports/tables/block1_grouped_cv_folds.csv`"
            if args.split_mode == "grouped"
            else "deterministic 5-fold random row split for leakage diagnostics"
        ),
    )

    print(f"Wrote {fold_scores_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {oof_path}")
    print(f"Wrote {coverage_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
