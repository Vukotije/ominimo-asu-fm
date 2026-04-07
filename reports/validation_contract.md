# Validation Contract

## Purpose

- Provide a leakage-safe local evaluation framework for `block1.csv`.
- Prevent repeated raw profiles from appearing in both train and validation within the same fold.
- Mirror competition scoring with insurer-wise and pooled MAE on non-null target rows only.

## Locked Decisions

- Validation scheme: grouped `5`-fold cross-validation.
- Random seed: `42`.
- Group identity is defined by `profile_hash` over raw shared profile columns only.
- `quote_id`, price columns, deductible columns, and derived columns are excluded from the hash.
- Deductibles remain model features later, but they do not define profile identity.
- Derived columns are excluded so hash identity stays stable even if feature engineering evolves.

## Hash Column Basis

- Hash column count: `124`
- Included hash columns: `claim_free_years, contractor_birthdate, coverage, is_driver_owner, municipality, municipality_crimes_per_1000, payment_frequency, postal_code, postal_code_0_to_15_years_inhabitants_ratio, postal_code_25_to_45_years_inhabitants_ratio, postal_code_45_to_65_years_inhabitants_ratio, postal_code_65_years_and_older_inhabitants_ratio, postal_code_address_density, postal_code_after_school_cares_within_3_km, postal_code_attractions_within_20_km, postal_code_average_household_size, postal_code_average_property_value, postal_code_cafes_within_3_km, postal_code_cinemas_within_10_km, postal_code_daycares_within_3_km, postal_code_department_stores_within_10_km, postal_code_distance_to_border, postal_code_general_practitioners_within_3_km, postal_code_groceries_within_3_km, postal_code_hospitals_excl_clinic_within_10_km, postal_code_hospitals_incl_clinic_within_10_km, postal_code_hotels_within_10_km, postal_code_households, postal_code_houses, postal_code_houses_built_05_to_15_ratio, postal_code_houses_built_45_to_65_ratio, postal_code_houses_built_65_to_75_ratio, postal_code_houses_built_75_to_85_ratio, postal_code_houses_built_85_to_95_ratio, postal_code_houses_built_95_to_05_ratio, postal_code_houses_built_before_1945_ratio, postal_code_latitude, postal_code_longitude, postal_code_multi_family_houses_ratio, postal_code_multi_person_households_without_children_ratio, postal_code_museums_within_10_km, postal_code_nearest_after_school_care_distance, postal_code_nearest_attraction_distance, postal_code_nearest_cafe_distance, postal_code_nearest_cinema_distance, postal_code_nearest_daycare_distance, postal_code_nearest_department_store_distance, postal_code_nearest_fire_station_distance, postal_code_nearest_general_practitioner_distance, postal_code_nearest_gp_post_service_distance, postal_code_nearest_groceries_distance, postal_code_nearest_hospital_excl_clinic_distance, postal_code_nearest_hospital_incl_clinic_distance, postal_code_nearest_hotel_distance, postal_code_nearest_ice_rink_distance, postal_code_nearest_library_distance, postal_code_nearest_motorway_ramp_distance, postal_code_nearest_museum_distance, postal_code_nearest_music_venue_distance, postal_code_nearest_performance_venue_distance, postal_code_nearest_pharmacy_distance, postal_code_nearest_primary_school_distance, postal_code_nearest_restaurant_distance, postal_code_nearest_sauna_distance, postal_code_nearest_secondary_school_distance, postal_code_nearest_secondary_school_havo_vwo_distance, postal_code_nearest_secondary_school_vmbo_distance, postal_code_nearest_snackbar_distance, postal_code_nearest_supermarket_distance, postal_code_nearest_swimming_pool_distance, postal_code_nearest_tanning_salon_distance, postal_code_nearest_train_station_distance, postal_code_nearest_train_transfer_station_distance, postal_code_owner_occupied_houses_ratio, postal_code_performance_venues_within_10_km, postal_code_population, postal_code_primary_schools_within_3_km, postal_code_rental_houses_ratio, postal_code_restaurants_within_3_km, postal_code_secondary_schools_havo_vwo_within_5_km, postal_code_secondary_schools_vmbo_within_5_km, postal_code_secondary_schools_within_5_km, postal_code_single_person_households_ratio, postal_code_snackbars_within_3_km, postal_code_social_benefit_recipients_ratio, postal_code_supermarkets_within_3_km, postal_code_two_parent_households_ratio, postal_code_urban_category, province, vehicle_age, vehicle_can_be_registered, vehicle_country_first_registration_date, vehicle_engine_size, vehicle_first_registration_date, vehicle_fuel_type, vehicle_gross_weight, vehicle_has_open_recall, vehicle_height, vehicle_inspection_expiry_date, vehicle_inspection_report_date, vehicle_is_imported, vehicle_is_imported_within_last_12_months, vehicle_is_marked_for_export, vehicle_last_registration_date, vehicle_length, vehicle_maker, vehicle_model, vehicle_net_max_power, vehicle_net_max_power_electric, vehicle_net_weight, vehicle_nominal_continuous_max_power, vehicle_number_of_cylinders, vehicle_number_of_doors, vehicle_number_of_seats, vehicle_odometer_verdict_code, vehicle_ownership_duration, vehicle_planned_annual_mileage, vehicle_power, vehicle_power_to_net_weight_ratio, vehicle_primary_color, vehicle_value_new, vehicle_width, vehicle_year_of_last_odometer_report, vehicle_years_since_country_first_registration`

## Explicit Exclusions

- Identifier columns: `quote_id`
- Target price columns: `Insurer_A_price, Insurer_B_price, Insurer_C_price, Insurer_D_price, Insurer_E_price, Insurer_F_price, Insurer_G_price, Insurer_H_price, Insurer_I_price, Insurer_J_price, Insurer_K_price`
- Deductible columns: `Insurer_A_deductible, Insurer_B_deductible, Insurer_C_deductible, Insurer_D_deductible, Insurer_E_deductible, Insurer_F_deductible, Insurer_G_deductible, Insurer_H_deductible, Insurer_I_deductible, Insurer_J_deductible, Insurer_K_deductible`
- Derived columns: `contractor_age, vehicle_age_from_dates, days_since_inspection_report, days_to_inspection_expiry`
- Dropped raw columns from locked preprocessing: `postal_code_houses_owned_by_rental_association_ratio, second_driver_birthdate, second_driver_claim_free_years, usage, vehicle_inspection_number_of_deficiencies_found, vehicle_is_taxi, vehicle_number_of_wheels, vehicle_number_plate`

## Leakage Checks

- Unique profile hashes assigned to more than one fold: `0`
- Fold row count range: `108258` to `108259`
- Fold unique-group count range: `69843` to `69928`
- Minimum insurer validation target rows in any fold: `22366`
- Rows that belong to exact duplicate groups excluding `quote_id`: `230451`

## Scoring Rules

- Per-insurer MAE: evaluate only validation rows where that insurer has a non-null target price.
- Pooled MAE: sum absolute errors across all scored insurer-row pairs, then divide by total scored insurer-row pairs.
- Target columns scored: `Insurer_A_price, Insurer_B_price, Insurer_C_price, Insurer_D_price, Insurer_E_price, Insurer_F_price, Insurer_G_price, Insurer_H_price, Insurer_I_price, Insurer_J_price, Insurer_K_price`

## Known Limitations

- Duplicate raw profiles with different targets still reflect hidden variation that the visible columns cannot separate.
- The fold builder balances total rows greedily; insurer-level imbalance is reported diagnostically rather than optimized in v1.
- Exact duplicate dropping is not part of fold construction and should be tested later as a separate training ablation.
