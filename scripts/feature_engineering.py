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

COVERAGE_TYPES: tuple[str, ...] = ("mtpl", "limited_casco", "casco")

FREQUENCY_ENCODING_COLUMNS = ("vehicle_model", "vehicle_maker", "municipality", "postal_code")

DEFAULT_TARGET_ENCODING_COLUMNS = ("vehicle_model", "vehicle_maker", "municipality", "postal_code")

# Per-insurer TE columns.  Empty dict = everyone uses DEFAULT_TARGET_ENCODING_COLUMNS.
# Province (12 values) adds a coarser geo signal that is safe even for sparse
# insurers like H (~113 k rows).  vehicle_fuel_type (7 values) helps K whose
# pricing varies strongly by fuel.
PER_INSURER_TE_COLUMNS: dict[str, tuple[str, ...]] = {
    "E": ("vehicle_model", "vehicle_maker", "municipality", "postal_code", "province", "postal_code_urban_category"),
    "H": ("vehicle_model", "vehicle_maker", "municipality", "postal_code", "province", "postal_code_urban_category"),
    "I": ("vehicle_model", "vehicle_maker", "municipality", "postal_code", "province", "vehicle_fuel_type"),
    "K": ("vehicle_model", "vehicle_maker", "municipality", "postal_code", "province", "vehicle_fuel_type"),
}


def te_columns_for_insurer(insurer: str) -> tuple[str, ...]:
    return PER_INSURER_TE_COLUMNS.get(insurer, DEFAULT_TARGET_ENCODING_COLUMNS)


# Per-insurer TE smoothing overrides.  H's sparse data (~113k rows) needs
# stronger smoothing to avoid overfitting high-cardinality TE maps.
PER_INSURER_TE_SMOOTHING: dict[str, float] = {
    "H": 50.0,
}


def te_smoothing_for_insurer(insurer: str, default_smoothing: float = 20.0) -> float:
    """Resolve effective TE smoothing for *insurer*: per-insurer override wins, else default."""
    return PER_INSURER_TE_SMOOTHING.get(insurer, default_smoothing)


def strip_coverage_interaction_features(feature_columns: list[str]) -> list[str]:
    """Remove fe_ columns that are constant or linearly redundant within a single coverage slice.

    Within a coverage-split model (e.g. mtpl-only), coverage_ordinal is constant,
    so every *_x_coverage / *_x_cov interaction is either all-zero, a duplicate
    of the base column, or a constant-scaled copy.  Stripping them avoids wasting
    tree budget.
    """
    return [
        c for c in feature_columns
        if c != "fe_coverage_ordinal"
        and "_x_coverage" not in c
        and not c.endswith("_x_cov")
        and "_x_cov_" not in c
    ]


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

    for col in present:
        letter = col.split("_")[1]
        frame[f"fe_ded_{letter}_available"] = ded_matrix[col].notna().astype("float64")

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
# Group 2b: Targeted features for hard insurers (E, H, I, K)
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

    if "vehicle_value_new" in frame.columns and "coverage" in frame.columns:
        cov_ord = frame["coverage"].map(COVERAGE_MAP).astype("float64")
        extras["fe_value_x_cov_risk"] = frame["vehicle_value_new"] * cov_ord

    geo_cols = [c for c in frame.columns
                if c.startswith("postal_code_") and "_within_" in c
                and frame[c].dtype in ("float64", "int64", "Float64", "Int64")]
    if geo_cols:
        extras["fe_geo_amenity_sum"] = frame[geo_cols].sum(axis=1)
        extras["fe_geo_amenity_max"] = frame[geo_cols].max(axis=1)

    if "vehicle_value_new" in frame.columns:
        log_value = np.log1p(frame["vehicle_value_new"].clip(lower=0))
    else:
        log_value = None

    if "postal_code_urban_category" in frame.columns and log_value is not None:
        urban = frame["postal_code_urban_category"].astype("category").cat.codes.astype("float64")
        extras["fe_urban_x_value"] = urban * log_value

    if "municipality_crimes_per_1000" in frame.columns and log_value is not None:
        log_crime = np.log1p(frame["municipality_crimes_per_1000"].clip(lower=0))
        extras["fe_crime_x_value"] = log_crime * log_value

    if "postal_code_address_density" in frame.columns and log_value is not None:
        log_density = np.log1p(frame["postal_code_address_density"].clip(lower=0))
        extras["fe_density_x_value"] = log_density * log_value

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 2c: Hard insurers (E, H, I, K) — deductible × coverage / risk interactions
# ---------------------------------------------------------------------------

@_register("hard_insurer_deductible_interactions")
def add_hard_insurer_deductible_interactions(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}
    cov_ord = None
    if "coverage" in frame.columns:
        cov_ord = frame["coverage"].map(COVERAGE_MAP).astype("float64")

    log_value = None
    if "vehicle_value_new" in frame.columns:
        log_value = np.log1p(frame["vehicle_value_new"].clip(lower=0))

    for letter in ("E", "H", "I", "K"):
        ded_col = f"Insurer_{letter}_deductible"
        if ded_col not in frame.columns:
            continue
        ded = frame[ded_col]
        if cov_ord is not None:
            extras[f"fe_ded_{letter}_x_coverage"] = ded * cov_ord
        if "claim_free_years" in frame.columns:
            extras[f"fe_ded_{letter}_x_cfy"] = ded * frame["claim_free_years"]
        if "contractor_age" in frame.columns:
            extras[f"fe_ded_{letter}_x_age"] = ded * frame["contractor_age"]
        if log_value is not None:
            extras[f"fe_ded_{letter}_x_value"] = ded * log_value
        if "vehicle_power" in frame.columns:
            extras[f"fe_ded_{letter}_x_power"] = ded * frame["vehicle_power"]
        vage = frame.get("vehicle_age_from_dates", frame.get("vehicle_age"))
        if vage is not None:
            extras[f"fe_ded_{letter}_x_vage"] = ded * vage
        if log_value is not None and cov_ord is not None:
            extras[f"fe_ded_{letter}_x_value_x_cov"] = ded * log_value * cov_ord

    if "province" in frame.columns and cov_ord is not None:
        prov_codes = frame["province"].astype("category").cat.codes.astype("float64")
        extras["fe_province_x_coverage"] = prov_codes * cov_ord

    return frame.assign(**extras) if extras else frame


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
            gap_days = (d2 - d1).dt.days.astype("float64")
            extras["fe_days_between_first_and_country_reg"] = gap_days
            extras["fe_log_reg_gap"] = np.log1p(gap_days.clip(lower=0))

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 4c: Mileage and driver-owner interaction features
# ---------------------------------------------------------------------------

@_register("mileage_interactions")
def add_mileage_interactions(frame: pd.DataFrame) -> pd.DataFrame:
    extras: dict[str, pd.Series] = {}

    mileage = frame.get("vehicle_planned_annual_mileage")
    age = frame.get("contractor_age")

    log_value = None
    if "vehicle_value_new" in frame.columns:
        log_value = np.log1p(frame["vehicle_value_new"].clip(lower=0))

    if mileage is not None and log_value is not None:
        extras["fe_mileage_x_value"] = mileage * log_value
    if mileage is not None and age is not None:
        extras["fe_mileage_x_age"] = mileage * age

    return frame.assign(**extras)


# ---------------------------------------------------------------------------
# Group 4d: Non-linear transforms for heavy-tailed insurers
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

    proximity_cols = _geo_proximity_columns(frame)
    if len(proximity_cols) >= 5:
        prox = frame[proximity_cols].copy()
        col_means = prox.mean()
        col_stds = prox.std().replace(0, 1)
        prox_normed = (prox - col_means) / col_stds
        prox_normed = prox_normed.fillna(0)
        extras["fe_geo_urbanization_score"] = prox_normed.mean(axis=1)

    _add_geo_log_features(frame, extras)
    return frame.assign(**extras)


def _geo_proximity_columns(frame: pd.DataFrame) -> list[str]:
    return [
        c for c in frame.columns
        if c.startswith("postal_code_") and ("_within_" in c)
        and frame[c].dtype in ("float64", "int64", "Float64", "Int64")
    ]


def _add_geo_log_features(frame: pd.DataFrame, extras: dict[str, pd.Series]) -> None:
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


def compute_geo_compression_state(train_frame: pd.DataFrame) -> dict:
    """Compute normalization constants from training data for fe_geo_urbanization_score."""
    proximity_cols = _geo_proximity_columns(train_frame)
    if len(proximity_cols) < 5:
        return {"proximity_cols": [], "col_means": {}, "col_stds": {}}
    prox = train_frame[proximity_cols]
    col_means = prox.mean()
    col_stds = prox.std().replace(0, 1)
    return {
        "proximity_cols": proximity_cols,
        "col_means": {k: float(v) for k, v in col_means.items()},
        "col_stds": {k: float(v) for k, v in col_stds.items()},
    }


def apply_geo_compression_state(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Apply geo_compression using pre-computed training-data normalization constants.

    Produces the same columns as add_geo_compression_features but uses saved
    means/stds so that train and inference normalizations are identical.
    """
    extras: dict[str, pd.Series] = {}
    proximity_cols = [c for c in state.get("proximity_cols", []) if c in frame.columns]
    if len(proximity_cols) >= 5:
        prox = frame[proximity_cols].copy()
        means = pd.Series(state["col_means"])
        stds = pd.Series(state["col_stds"])
        prox_normed = (prox - means) / stds
        prox_normed = prox_normed.fillna(0)
        extras["fe_geo_urbanization_score"] = prox_normed.mean(axis=1)

    _add_geo_log_features(frame, extras)
    return frame.assign(**extras) if extras else frame


# ---------------------------------------------------------------------------
# Group 6: Target / frequency encoding  (fold-aware to prevent leakage)
# ---------------------------------------------------------------------------

@_register("frequency_encoding")
def add_frequency_encoding_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Frequency encoding — safe without fold structure."""
    extras: dict[str, pd.Series] = {}
    n = len(frame)

    for col in FREQUENCY_ENCODING_COLUMNS:
        if col not in frame.columns:
            continue
        counts = frame[col].value_counts(dropna=False)
        extras[f"fe_{col}_freq"] = frame[col].map(counts).astype("float64") / n

    return frame.assign(**extras)


def add_frequency_encoding_from_train(
    train_frame: pd.DataFrame,
    *other_frames: pd.DataFrame,
) -> tuple[pd.DataFrame, ...]:
    """
    Frequency encoding using only train_frame counts / len(train_frame).
    Safe for grouped CV when applied after train/valid split.
    """
    n = max(len(train_frame), 1)
    count_maps: dict[str, pd.Series] = {}
    for col in FREQUENCY_ENCODING_COLUMNS:
        if col not in train_frame.columns:
            continue
        count_maps[col] = train_frame[col].value_counts(dropna=False)

    def apply_maps(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col, counts in count_maps.items():
            if col not in out.columns:
                continue
            out[f"fe_{col}_freq"] = (
                out[col].map(counts).fillna(0).astype("float64") / n
            )
        return out

    train_out = apply_maps(train_frame)
    others_out = tuple(apply_maps(f) for f in other_frames)
    return (train_out, *others_out)


def _te_category_key(value) -> str:
    if pd.isna(value):
        return "__NA__"
    return str(value)


def compute_frequency_encoding_state(train_frame: pd.DataFrame) -> dict:
    """
    JSON-serializable counts for train-only frequency encoding (Block 1 reference).
    Matches add_frequency_encoding_from_train: denominator n = len(train_frame), unknown → 0 before divide.
    """
    n = max(len(train_frame), 1)
    per_column: dict[str, dict[str, int]] = {}
    columns: list[str] = []
    for col in FREQUENCY_ENCODING_COLUMNS:
        if col not in train_frame.columns:
            continue
        columns.append(col)
        counts = train_frame[col].value_counts(dropna=False)
        per_column[col] = {_te_category_key(k): int(v) for k, v in counts.items()}
    return {"n_rows": int(n), "columns": columns, "per_column": per_column}


def apply_frequency_encoding_state(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Add fe_<col>_freq using state from compute_frequency_encoding_state (same names/scaling as add_frequency_encoding_from_train)."""
    out = frame.copy()
    n = max(int(state["n_rows"]), 1)
    for col in state.get("columns", []):
        if col not in out.columns:
            continue
        keymap = state.get("per_column", {}).get(col, {})
        keys = out[col].map(_te_category_key)
        freq_counts = keys.map(keymap).fillna(0).astype("float64")
        out[f"fe_{col}_freq"] = freq_counts / n
    return out


def compute_target_encoding_state(
    train_frame: pd.DataFrame,
    target_column: str,
    columns: list[str] | None = None,
    smoothing: float = 20.0,
) -> dict:
    """
    Fit smoothed target means on train_frame; returns JSON-serializable dict
    for apply_target_encoding_state / persistence.
    """
    if columns is None:
        columns = list(DEFAULT_TARGET_ENCODING_COLUMNS)
    columns = [c for c in columns if c in train_frame.columns and target_column in train_frame.columns]
    global_mean = float(train_frame[target_column].mean())
    per_column: dict[str, dict[str, float]] = {}
    for col in columns:
        agg = train_frame.groupby(col, observed=True)[target_column].agg(["mean", "count"])
        smooth = (agg["mean"] * agg["count"] + global_mean * smoothing) / (agg["count"] + smoothing)
        per_column[col] = {_te_category_key(k): float(v) for k, v in smooth.items()}
    return {
        "smoothing": float(smoothing),
        "target_column": target_column,
        "global_mean": global_mean,
        "columns": columns,
        "per_column": per_column,
    }


def apply_target_encoding_state(frame: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Add fe_<col>_te columns using a state dict from compute_target_encoding_state."""
    out = frame.copy()
    gm = float(state["global_mean"])
    for col in state.get("columns", []):
        if col not in out.columns:
            continue
        enc_name = f"fe_{col}_te"
        cmap = state.get("per_column", {}).get(col, {})
        keys = out[col].map(_te_category_key)
        out[enc_name] = keys.map(cmap).fillna(gm).astype("float64")
    return out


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
        columns = list(DEFAULT_TARGET_ENCODING_COLUMNS)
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
    exclude_groups: list[str] | None = None,
) -> pd.DataFrame:
    """Apply every registered feature group, optionally skipping some (e.g. frequency_encoding for CV)."""
    return apply_feature_groups(frame, exclude=exclude_groups)
