# Block1 Preprocessing Summary

- Reference date used for derived age and time deltas: `2025-12-27`
- Parsed date columns: `contractor_birthdate, second_driver_birthdate, vehicle_first_registration_date, vehicle_country_first_registration_date, vehicle_last_registration_date, vehicle_inspection_report_date, vehicle_inspection_expiry_date`
- Normalized yes/no columns: `is_driver_owner, vehicle_is_imported, vehicle_is_imported_within_last_12_months, vehicle_can_be_registered, vehicle_has_open_recall, vehicle_is_marked_for_export, vehicle_is_taxi`
- Derived columns: `contractor_age, has_second_driver, second_driver_age, vehicle_age_from_dates, days_since_inspection_report, days_to_inspection_expiry, claim_free_years_bin, contractor_age_bin, vehicle_age_bin, vehicle_value_new_bin, vehicle_planned_annual_mileage_bin`

## Notes

- Price columns remain nullable because null means the insurer declined to quote.
- The preprocessing logic is designed to be reused later on Blocks 2 and 3, where price columns are absent.
