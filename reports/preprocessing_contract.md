# Preprocessing Contract

## Locked Decisions

- `quote_id` is kept only as an identifier: `quote_id`
- Insurer deductibles are kept as model features: `Insurer_A_deductible, Insurer_B_deductible, Insurer_C_deductible, Insurer_D_deductible, Insurer_E_deductible, Insurer_F_deductible, Insurer_G_deductible, Insurer_H_deductible, Insurer_I_deductible, Insurer_J_deductible, Insurer_K_deductible`
- Insurer prices are training targets only and are never used as shared test-time features.
- Known date columns are parsed explicitly with `%d/%m/%Y` and invalid parses become `NaT`.
- Yes/no columns are normalized to booleans.
- Numeric columns remain unscaled for the first baseline.
- Columns with `100%` missingness or `>90%` missingness are dropped by default.
- Columns between `80%` and `90%` missingness are kept for now but flagged for review.

## Dropped Columns

- `postal_code_houses_owned_by_rental_association_ratio`: `fully_missing`
- `second_driver_birthdate`: `fully_missing`
- `second_driver_claim_free_years`: `fully_missing`
- `usage`: `constant_feature`
- `vehicle_inspection_number_of_deficiencies_found`: `constant_feature`
- `vehicle_is_taxi`: `constant_feature`
- `vehicle_number_of_wheels`: `constant_feature`
- `vehicle_number_plate`: `identifier_like_high_cardinality`

## Kept Derived Columns

- `contractor_age`
- `vehicle_age_from_dates`
- `days_since_inspection_report`
- `days_to_inspection_expiry`

## Review Columns

- `postal_code_houses_built_05_to_15_ratio`
- `postal_code_houses_built_45_to_65_ratio`
- `postal_code_houses_built_65_to_75_ratio`
- `postal_code_houses_built_75_to_85_ratio`
- `postal_code_houses_built_85_to_95_ratio`
- `postal_code_houses_built_95_to_05_ratio`
- `postal_code_houses_built_before_1945_ratio`

## Resolved Major Decisions

- `vehicle_number_plate` is treated as an identifier-like high-cardinality field and dropped.
- The second-driver raw fields are dropped because they are fully missing in `block1`, and `has_second_driver` is not carried forward unless real second-driver data exists.
- Highly sparse postal-code context columns above the drop threshold are removed; columns in the review band are kept only for the first baseline and should be validated empirically later.
- The reference date for derived age and time-delta features remains a dataset-level proxy, so those derived features should be treated as baseline features rather than ground-truth time measurements.

## Remaining Uncertainties

- The value of the review-band sparse context columns should be tested empirically in baseline model ablations.
- The proxy reference date may still be weaker than a true quote timestamp if that timestamp exists outside the provided data.

## Block Alignment

- `block1`: `139` non-target features after preprocessing.
- `block2`: `139` non-target features after preprocessing.
- `block3`: `139` non-target features after preprocessing.
