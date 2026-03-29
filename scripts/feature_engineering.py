#!/usr/bin/env python3
"""
Modular feature engineering for insurer price prediction.

Each feature group is a standalone function that takes a DataFrame and returns
it with new columns appended.  Groups are registered in FEATURE_GROUPS so they
can be applied selectively or all at once.

Usage:
    from feature_engineering import add_all_engineered_features, apply_feature_groups
    frame = add_all_engineered_features(frame)          # everything
    frame = apply_feature_groups(frame, include=["cross_deductible", "interactions"])
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import numpy as np
import pandas as pd

FeatureGroupFn = Callable[[pd.DataFrame], pd.DataFrame]
FEATURE_GROUPS: OrderedDict[str, FeatureGroupFn] = OrderedDict()

ALL_DEDUCTIBLE_COLUMNS = [f"Insurer_{letter}_deductible" for letter in "ABCDEFGHIJK"]
COVERAGE_MAP = {"mtpl": 0, "limited_casco": 1, "casco": 2}


def _register(name: str):
    def decorator(fn: FeatureGroupFn) -> FeatureGroupFn:
        FEATURE_GROUPS[name] = fn
        return fn
    return decorator


def list_feature_groups() -> list[str]:
    return list(FEATURE_GROUPS.keys())


def engineered_column_names(frame: pd.DataFrame, groups: list[str] | None = None) -> list[str]:
    """Return the names of columns that would be added by the requested groups."""
    before = set(frame.columns)
    enriched = apply_feature_groups(frame.head(5).copy(), include=groups)
    return [c for c in enriched.columns if c not in before]


def _cut_code_series(
    series: pd.Series,
    bins: list[float],
    include_lowest: bool = True,
) -> pd.Series:
    """Return stable float bin codes with NaN preserved for missing values."""
    return pd.cut(series, bins=bins, labels=False, include_lowest=include_lowest).astype("float64")


def _age_bin_codes(age: pd.Series) -> pd.Series:
    return _cut_code_series(age, bins=[0, 24, 34, 44, 54, 64, np.inf], include_lowest=True)


def _claim_free_bin_codes(claim_free_years: pd.Series) -> pd.Series:
    return _cut_code_series(
        claim_free_years,
        bins=[-np.inf, -1, 0, 2, 5, 10, 15, np.inf],
        include_lowest=True,
    )


def _vehicle_value_bin_codes(vehicle_value_new: pd.Series) -> pd.Series:
    # Fixed bins avoid train-fitted thresholds and stay stable across blocks.
    return _cut_code_series(
        vehicle_value_new.clip(lower=0),
        bins=[0, 8000, 15000, 25000, 40000, np.inf],
        include_lowest=True,
    )


def _vehicle_power_bin_codes(vehicle_power: pd.Series) -> pd.Series:
    return _cut_code_series(
        vehicle_power.clip(lower=0),
        bins=[0, 70, 100, 130, 170, np.inf],
        include_lowest=True,
    )


# ---------------------------------------------------------------------------
# Group 1: Cross-insurer deductible features
# ---------------------------------------------------------------------------

@_register("cross_deductible")
def add_cross_deductible_features(frame: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in ALL_DEDUCTIBLE_COLUMNS if c in frame.columns]
    if not present:
        return frame

    ded_matrix = frame[present].copy()

    frame["fe_deductible_mean"] = ded_matrix.mean(axis=1)
    frame["fe_deductible_std"] = ded_matrix.std(axis=1)
    frame["fe_deductible_min"] = ded_matrix.min(axis=1)
    frame["fe_deductible_max"] = ded_matrix.max(axis=1)
    frame["fe_deductible_spread"] = frame["fe_deductible_max"] - frame["fe_deductible_min"]
    frame["fe_quoted_insurer_count"] = ded_matrix.notna().sum(axis=1).astype("float64")
    frame["fe_deductible_nonzero_count"] = (ded_matrix > 0).sum(axis=1).astype("float64")
    frame["fe_deductible_zero_count"] = ((ded_matrix == 0) & ded_matrix.notna()).sum(axis=1).astype("float64")

    return frame


# ---------------------------------------------------------------------------
# Group 1b: Per-insurer deductible positioning (relative to market)
# ---------------------------------------------------------------------------

@_register("deductible_ratios")
def add_deductible_ratio_features(frame: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in ALL_DEDUCTIBLE_COLUMNS if c in frame.columns]
    if len(present) < 2:
        return frame

    ded_matrix = frame[present].copy()
    row_mean = ded_matrix.mean(axis=1).replace(0, np.nan)
    row_median = ded_matrix.median(axis=1).replace(0, np.nan)
    ranked = ded_matrix.rank(axis=1, method="average", na_option="keep")

    extras: dict[str, pd.Series] = {}
    for col in present:
        letter = col.split("_")[1]
        extras[f"fe_ded_{letter}_ratio_to_mean"] = frame[col] / row_mean
        extras[f"fe_ded_{letter}_rank"] = ranked[col]

    extras["fe_deductible_median"] = ded_matrix.median(axis=1)
    extras["fe_deductible_cv"] = ded_matrix.std(axis=1) / row_mean

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 2: Actuarial interaction features
# ---------------------------------------------------------------------------

@_register("interactions")
def add_interaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    if "payment_frequency" in frame.columns:
        is_yearly = (frame["payment_frequency"] == "yearly")
        extras["fe_payment_is_yearly"] = is_yearly.astype("float64")
        if "contractor_age" in frame.columns:
            extras["fe_age_x_yearly"] = frame["contractor_age"] * is_yearly
        if "claim_free_years" in frame.columns:
            extras["fe_claim_years_x_yearly"] = frame["claim_free_years"] * is_yearly
        if "vehicle_value_new" in frame.columns:
            extras["fe_value_x_yearly"] = frame["vehicle_value_new"] * is_yearly

    if "coverage" in frame.columns:
        cov_ord = frame["coverage"].map(COVERAGE_MAP).astype("float64")
        extras["fe_coverage_ordinal"] = cov_ord
        if "contractor_age" in frame.columns:
            extras["fe_age_x_coverage"] = frame["contractor_age"] * cov_ord
        if "claim_free_years" in frame.columns:
            extras["fe_claim_years_x_coverage"] = frame["claim_free_years"] * cov_ord
        if "vehicle_value_new" in frame.columns:
            extras["fe_value_x_coverage"] = frame["vehicle_value_new"] * cov_ord
        if "vehicle_power" in frame.columns:
            extras["fe_power_x_coverage"] = frame["vehicle_power"] * cov_ord

    if "contractor_age" in frame.columns and "claim_free_years" in frame.columns:
        extras["fe_age_x_claim_years"] = frame["contractor_age"] * frame["claim_free_years"]
    if "vehicle_power" in frame.columns and "contractor_age" in frame.columns:
        extras["fe_power_x_age"] = frame["vehicle_power"] * frame["contractor_age"]
    if "vehicle_value_new" in frame.columns and "contractor_age" in frame.columns:
        extras["fe_value_x_age"] = frame["vehicle_value_new"] * frame["contractor_age"]

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 2b: Coverage / risk regime surfaces (row-wise only)
# ---------------------------------------------------------------------------

@_register("risk_surfaces_v2")
def add_risk_surfaces_v2(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    coverage = frame.get("coverage")
    age = frame.get("contractor_age")
    cfy = frame.get("claim_free_years")
    vehicle_value = frame.get("vehicle_value_new")
    vehicle_power = frame.get("vehicle_power")
    payment_frequency = frame.get("payment_frequency")

    age_code = _age_bin_codes(age) if age is not None else None
    cfy_code = _claim_free_bin_codes(cfy) if cfy is not None else None
    value_code = _vehicle_value_bin_codes(vehicle_value) if vehicle_value is not None else None
    power_code = _vehicle_power_bin_codes(vehicle_power) if vehicle_power is not None else None
    log_value = np.log1p(vehicle_value.clip(lower=0)) if vehicle_value is not None else None
    log_power = np.log1p(vehicle_power.clip(lower=0)) if vehicle_power is not None else None

    cov_mtpl = cov_limited = cov_casco = cov_code = None
    if coverage is not None:
        cov_mtpl = (coverage == "mtpl").astype("float64")
        cov_limited = (coverage == "limited_casco").astype("float64")
        cov_casco = (coverage == "casco").astype("float64")
        cov_code = coverage.map(COVERAGE_MAP).astype("float64")

        extras["fe_cov_is_mtpl_v2"] = cov_mtpl
        extras["fe_cov_is_limited_casco_v2"] = cov_limited
        extras["fe_cov_is_casco_v2"] = cov_casco

        if age is not None:
            extras["fe_age_x_cov_mtpl_v2"] = age * cov_mtpl
            extras["fe_age_x_cov_limited_casco_v2"] = age * cov_limited
            extras["fe_age_x_cov_casco_v2"] = age * cov_casco
        if cfy is not None:
            extras["fe_claim_years_x_cov_mtpl_v2"] = cfy * cov_mtpl
            extras["fe_claim_years_x_cov_limited_casco_v2"] = cfy * cov_limited
            extras["fe_claim_years_x_cov_casco_v2"] = cfy * cov_casco
        if log_value is not None:
            extras["fe_log_value_x_cov_mtpl_v2"] = log_value * cov_mtpl
            extras["fe_log_value_x_cov_limited_casco_v2"] = log_value * cov_limited
            extras["fe_log_value_x_cov_casco_v2"] = log_value * cov_casco
        if log_power is not None:
            extras["fe_log_power_x_cov_mtpl_v2"] = log_power * cov_mtpl
            extras["fe_log_power_x_cov_limited_casco_v2"] = log_power * cov_limited
            extras["fe_log_power_x_cov_casco_v2"] = log_power * cov_casco

    if age_code is not None and cfy_code is not None:
        extras["fe_age_cfy_surface_tier_v2"] = age_code * 7 + cfy_code

        if value_code is not None:
            extras["fe_age_cfy_value_surface_tier_v2"] = age_code * 35 + cfy_code * 5 + value_code
        if power_code is not None:
            extras["fe_age_cfy_power_surface_tier_v2"] = age_code * 35 + cfy_code * 5 + power_code

    if cfy is not None and log_value is not None:
        extras["fe_claim_years_x_log_value_v2"] = cfy * log_value
    if cfy is not None and log_power is not None:
        extras["fe_claim_years_x_log_power_v2"] = cfy * log_power
    if age is not None and cfy is not None and log_value is not None:
        extras["fe_age_x_claim_years_x_log_value_v2"] = age * cfy * log_value
    if age is not None and cfy is not None and log_power is not None:
        extras["fe_age_x_claim_years_x_log_power_v2"] = age * cfy * log_power

    young_or_lowexp = None
    if age is not None and cfy is not None:
        young_or_lowexp = ((age < 35) | (cfy <= 2)).astype("float64")
        extras["fe_young_or_lowexp_v2"] = young_or_lowexp
    if young_or_lowexp is not None and value_code is not None:
        extras["fe_young_or_lowexp_high_value_v2"] = young_or_lowexp * (value_code >= 3).astype("float64")
    if young_or_lowexp is not None and power_code is not None:
        extras["fe_young_or_lowexp_high_power_v2"] = young_or_lowexp * (power_code >= 3).astype("float64")

    if payment_frequency is not None:
        yearly = (payment_frequency == "yearly").astype("float64")
        # Block 1 yearly rows only score for insurer A, so keep these features explicit.
        extras["fe_a_yearly_regime_v2"] = yearly

        if age_code is not None:
            extras["fe_a_yearly_age_tier_v2"] = yearly * age_code
        if cfy_code is not None:
            extras["fe_a_yearly_claim_tier_v2"] = yearly * cfy_code
        if value_code is not None:
            extras["fe_a_yearly_value_tier_v2"] = yearly * value_code
        if power_code is not None:
            extras["fe_a_yearly_power_tier_v2"] = yearly * power_code
        if log_value is not None:
            extras["fe_a_yearly_x_log_value_v2"] = yearly * log_value
        if log_power is not None:
            extras["fe_a_yearly_x_log_power_v2"] = yearly * log_power
        if young_or_lowexp is not None:
            extras["fe_a_yearly_young_or_lowexp_v2"] = yearly * young_or_lowexp
        if cov_mtpl is not None and cov_limited is not None and cov_casco is not None:
            extras["fe_a_yearly_mtpl_v2"] = yearly * cov_mtpl
            extras["fe_a_yearly_limited_casco_v2"] = yearly * cov_limited
            extras["fe_a_yearly_casco_v2"] = yearly * cov_casco
        if cov_code is not None and age_code is not None:
            extras["fe_a_yearly_cov_age_surface_v2"] = yearly * (cov_code * 10 + age_code)
        if cfy_code is not None and value_code is not None:
            extras["fe_a_yearly_claim_value_surface_v2"] = yearly * (cfy_code * 5 + value_code)

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 2c: Targeted features for hard insurers (E, I, K)
# ---------------------------------------------------------------------------

@_register("hard_insurer_targets")
def add_hard_insurer_features(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    age = frame.get("contractor_age")
    cfy = frame.get("claim_free_years")

    if age is not None and cfy is not None:
        extras["fe_is_young_new_driver"] = (
            (age < 25) & (cfy <= 0)
        ).astype("float64")

        extras["fe_is_young_low_experience"] = (
            (age < 30) & (cfy < 3)
        ).astype("float64")

        driving_years = (age - 18).clip(lower=1)
        extras["fe_cfy_per_driving_year"] = cfy / driving_years

        extras["fe_age_cfy_ratio"] = age / cfy.clip(lower=1)

        age_bin = np.where(age < 25, 0,
                  np.where(age < 35, 1,
                  np.where(age < 50, 2, 3)))
        cfy_bin = np.where(cfy <= 0, 0,
                  np.where(cfy <= 5, 1,
                  np.where(cfy <= 15, 2, 3)))
        extras["fe_age_cfy_risk_tier"] = (age_bin * 4 + cfy_bin).astype("float64")

    if age is not None and "vehicle_power" in frame.columns:
        power = frame["vehicle_power"]
        extras["fe_young_power_risk"] = (
            (age < 25).astype("float64") * power
        )

    if cfy is not None and "vehicle_value_new" in frame.columns:
        extras["fe_newdriver_value_risk"] = (
            (cfy <= 0).astype("float64") * frame["vehicle_value_new"]
        )

    geo_cols = [c for c in frame.columns
                if c.startswith("postal_code_") and "_within_" in c
                and frame[c].dtype in ("float64", "int64", "Float64", "Int64")]
    if geo_cols:
        extras["fe_geo_amenity_sum"] = frame[geo_cols].sum(axis=1)
        extras["fe_geo_amenity_max"] = frame[geo_cols].max(axis=1)

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 3: Risk scoring features
# ---------------------------------------------------------------------------

@_register("risk_scores")
def add_risk_score_features(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    if "claim_free_years" in frame.columns:
        cfy = frame["claim_free_years"]
        extras["fe_is_penalized"] = (cfy < 0).astype("float64")
        extras["fe_is_new_driver"] = (cfy == 0).astype("float64")
        extras["fe_claim_free_years_capped"] = cfy.clip(-3, 30)

    if "contractor_age" in frame.columns:
        age = frame["contractor_age"]
        extras["fe_young_driver"] = (age < 25).astype("float64")
        extras["fe_senior_driver"] = (age > 70).astype("float64")
        extras["fe_driving_experience_proxy"] = (age - 18).clip(lower=0)

    if "contractor_age" in frame.columns and "vehicle_power" in frame.columns:
        extras["fe_young_high_power"] = (
            (frame["contractor_age"] < 25) & (frame["vehicle_power"] > 100)
        ).astype("float64")

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 4: Vehicle derived features
# ---------------------------------------------------------------------------

@_register("vehicle_derived")
def add_vehicle_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    vage = frame.get("vehicle_age_from_dates", frame.get("vehicle_age"))
    if vage is not None and "vehicle_value_new" in frame.columns:
        depreciation = np.power(0.85, vage.clip(lower=0))
        extras["fe_vehicle_current_value"] = frame["vehicle_value_new"] * depreciation
        extras["fe_vehicle_depreciation_ratio"] = depreciation

    if "vehicle_power" in frame.columns and "vehicle_net_weight" in frame.columns:
        weight = frame["vehicle_net_weight"].replace(0, np.nan)
        extras["fe_power_per_weight"] = frame["vehicle_power"] / weight

    if "vehicle_value_new" in frame.columns and "vehicle_power" in frame.columns:
        power = frame["vehicle_power"].replace(0, np.nan)
        extras["fe_value_per_power"] = frame["vehicle_value_new"] / power

    if "vehicle_planned_annual_mileage" in frame.columns and vage is not None:
        safe_vage = vage.clip(lower=0.5)
        extras["fe_mileage_per_vehicle_year"] = frame["vehicle_planned_annual_mileage"] / safe_vage

    if "vehicle_engine_size" in frame.columns and "vehicle_number_of_cylinders" in frame.columns:
        cyls = frame["vehicle_number_of_cylinders"].replace(0, np.nan)
        extras["fe_engine_size_per_cylinder"] = frame["vehicle_engine_size"] / cyls

    has_dims = all(c in frame.columns for c in ["vehicle_length", "vehicle_width", "vehicle_height"])
    if has_dims:
        extras["fe_vehicle_volume_proxy"] = (
            frame["vehicle_length"] * frame["vehicle_width"] * frame["vehicle_height"] / 1e9
        )

    if "vehicle_gross_weight" in frame.columns and "vehicle_net_weight" in frame.columns:
        extras["fe_weight_surplus"] = frame["vehicle_gross_weight"] - frame["vehicle_net_weight"]

    if "vehicle_fuel_type" in frame.columns:
        ft = frame["vehicle_fuel_type"].astype(str).str.lower()
        extras["fe_is_electric"] = ft.str.contains("electric", na=False).astype("float64")
        extras["fe_is_diesel"] = ft.str.contains("diesel", na=False).astype("float64")

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 4b: Profile / administrative features (friend's suggestions)
# ---------------------------------------------------------------------------

@_register("profile_admin")
def add_profile_admin_features(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    vage = frame.get("vehicle_age_from_dates", frame.get("vehicle_age"))
    if "vehicle_ownership_duration" in frame.columns and vage is not None:
        safe_vage = vage.clip(lower=0.5)
        extras["fe_ownership_duration_share"] = frame["vehicle_ownership_duration"] / safe_vage

    if "claim_free_years" in frame.columns:
        extras["fe_has_negative_claim_free_years"] = (
            frame["claim_free_years"] < 0
        ).astype("float64")

    if "days_to_inspection_expiry" in frame.columns:
        extras["fe_is_inspection_overdue"] = (
            frame["days_to_inspection_expiry"] < 0
        ).astype("float64")

    if "vehicle_first_registration_date" in frame.columns and "vehicle_country_first_registration_date" in frame.columns:
        d1 = frame["vehicle_first_registration_date"]
        d2 = frame["vehicle_country_first_registration_date"]
        if pd.api.types.is_datetime64_any_dtype(d1) and pd.api.types.is_datetime64_any_dtype(d2):
            extras["fe_days_between_first_and_country_reg"] = (d2 - d1).dt.days.astype("float64")

    review_cols = [
        c for c in frame.columns
        if c.startswith("postal_code_houses_built_")
    ]
    if review_cols:
        extras["fe_n_missing_review_columns"] = frame[review_cols].isna().sum(axis=1).astype("float64")

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 4c: Non-linear transforms for heavy-tailed insurers
# ---------------------------------------------------------------------------

@_register("nonlinear_transforms")
def add_nonlinear_transform_features(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    if "vehicle_value_new" in frame.columns:
        extras["fe_log_vehicle_value"] = np.log1p(frame["vehicle_value_new"].clip(lower=0))

    if "vehicle_power" in frame.columns:
        extras["fe_log_vehicle_power"] = np.log1p(frame["vehicle_power"].clip(lower=0))
        extras["fe_power_squared"] = frame["vehicle_power"] ** 2

    if "contractor_age" in frame.columns:
        age = frame["contractor_age"]
        extras["fe_age_squared"] = age ** 2
        extras["fe_age_bucket"] = pd.cut(
            age, bins=[0, 22, 26, 35, 50, 65, 120], labels=False
        ).astype("float64")

    if "claim_free_years" in frame.columns:
        cfy = frame["claim_free_years"]
        extras["fe_claim_years_bucket"] = pd.cut(
            cfy, bins=[-20, -1, 0, 3, 8, 15, 50], labels=False
        ).astype("float64")

    if "vehicle_planned_annual_mileage" in frame.columns:
        extras["fe_log_mileage"] = np.log1p(
            frame["vehicle_planned_annual_mileage"].clip(lower=0)
        )

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 5: Geographic compression
# ---------------------------------------------------------------------------

@_register("geo_compression")
def add_geo_compression_features(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    proximity_cols = [
        c for c in frame.columns
        if c.startswith("postal_code_") and ("_within_" in c)
        and frame[c].dtype in ("float64", "int64", "Float64", "Int64")
    ]
    if len(proximity_cols) >= 5:
        prox = frame[proximity_cols].copy()
        col_means = prox.mean()
        col_stds = prox.std().replace(0, 1)
        prox_normed = (prox - col_means) / col_stds
        prox_normed = prox_normed.fillna(0)
        extras["fe_geo_urbanization_score"] = prox_normed.mean(axis=1)

    if "municipality_crimes_per_1000" in frame.columns:
        extras["fe_log_crime_rate"] = np.log1p(
            frame["municipality_crimes_per_1000"].clip(lower=0)
        )

    if "postal_code_address_density" in frame.columns:
        extras["fe_log_address_density"] = np.log1p(
            frame["postal_code_address_density"].clip(lower=0)
        )

    if "postal_code_distance_to_border" in frame.columns:
        extras["fe_log_distance_to_border"] = np.log1p(
            frame["postal_code_distance_to_border"].clip(lower=0)
        )

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 6: Target / frequency encoding  (fold-aware to prevent leakage)
# ---------------------------------------------------------------------------

@_register("frequency_encoding")
def add_frequency_encoding_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Frequency encoding — safe without fold structure."""
    extras: dict[str, pd.Series] = {}
    n = len(frame)

    for col in ("vehicle_model", "vehicle_maker", "municipality", "postal_code"):
        if col not in frame.columns:
            continue
        counts = frame[col].value_counts(dropna=False)
        extras[f"fe_{col}_freq"] = frame[col].map(counts).astype("float64") / n

    return frame.assign(**extras)


def add_target_encoding(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    target_column: str,
    columns: list[str] | None = None,
    smoothing: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit target encoding on train_frame and apply to both frames.

    This must be called per-fold to avoid leakage, so it is NOT registered
    as a standard feature group. Callers (training scripts) invoke this
    explicitly after the train/valid split.
    """
    if columns is None:
        columns = ["vehicle_model", "vehicle_maker", "municipality"]
    columns = [c for c in columns if c in train_frame.columns]

    global_mean = train_frame[target_column].mean()

    for col in columns:
        agg = train_frame.groupby(col, observed=True)[target_column].agg(["mean", "count"])
        smooth_mean = (agg["mean"] * agg["count"] + global_mean * smoothing) / (agg["count"] + smoothing)
        enc_name = f"fe_{col}_te"
        train_frame = train_frame.copy()
        valid_frame = valid_frame.copy()
        train_frame[enc_name] = train_frame[col].map(smooth_mean).fillna(global_mean).astype("float64")
        valid_frame[enc_name] = valid_frame[col].map(smooth_mean).fillna(global_mean).astype("float64")

    return train_frame, valid_frame


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def apply_feature_groups(
    frame: pd.DataFrame,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """Apply selected feature groups to the frame."""
    groups = list(FEATURE_GROUPS.keys()) if include is None else include
    if exclude:
        groups = [g for g in groups if g not in set(exclude)]
    for name in groups:
        if name not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group: {name}")
        frame = FEATURE_GROUPS[name](frame)
    return frame


def add_all_engineered_features(
    frame: pd.DataFrame,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> pd.DataFrame:
    """Apply registered feature groups; use include/exclude to toggle groups such as risk_surfaces_v2."""
    return apply_feature_groups(frame, include=include, exclude=exclude)
