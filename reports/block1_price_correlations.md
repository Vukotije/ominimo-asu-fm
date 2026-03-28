# Block 1 — Feature correlations with price

Targets and methodology:

- **Median quoted price** (per `quote_id`): median of non-null `Insurer_*_price` values. Useful for a single-number summary per quote; insurer-specific deductibles are excluded as predictors here because they are not aligned with a pooled median.
- **Long quotes (sample)**: up to `500,000` insurer-quote rows with a non-null price; includes the **deductible for that same insurer** as a feature. Pearson / Spearman measure linear / monotonic association on the sample.
- Rows with at least one quote used for median-price correlations: `539,534`.
- Long-format sample size: `499,994`.

## Strongest Pearson correlations with **median quoted price**


| Feature                                          | Pearson r | n (pairwise) |
| ------------------------------------------------ | --------- | ------------ |
| `contractor_age`                                 | -0.2289   | 539,534      |
| `claim_free_years`                               | -0.2129   | 539,534      |
| `vehicle_value_new`                              | 0.1744    | 536,805      |
| `vehicle_power`                                  | 0.1715    | 538,646      |
| `vehicle_net_weight`                             | 0.1707    | 539,534      |
| `vehicle_net_max_power`                          | 0.1609    | 503,532      |
| `vehicle_gross_weight`                           | 0.1575    | 539,439      |
| `vehicle_engine_size`                            | 0.1356    | 503,408      |
| `postal_code_department_stores_within_10_km`     | 0.1252    | 513,389      |
| `vehicle_ownership_duration`                     | -0.1187   | 517,043      |
| `postal_code_primary_schools_within_3_km`        | 0.1145    | 517,075      |
| `postal_code_hospitals_excl_clinic_within_10_km` | 0.1125    | 406,800      |
| `postal_code_hospitals_incl_clinic_within_10_km` | 0.1100    | 476,357      |
| `postal_code_daycares_within_3_km`               | 0.1099    | 516,668      |
| `postal_code_cinemas_within_10_km`               | 0.1093    | 422,577      |
| `postal_code_museums_within_10_km`               | 0.1092    | 490,667      |
| `postal_code_supermarkets_within_3_km`           | 0.1088    | 505,416      |
| `postal_code_secondary_schools_vmbo_within_5_km` | 0.1083    | 462,015      |
| `postal_code_after_school_cares_within_3_km`     | 0.1083    | 513,030      |
| `postal_code_secondary_schools_within_5_km`      | 0.1080    | 464,517      |
| `postal_code_urban_category`                     | -0.1050   | 539,002      |
| `postal_code_performance_venues_within_10_km`    | 0.1046    | 466,303      |
| `vehicle_number_of_cylinders`                    | 0.1031    | 504,422      |
| `postal_code_general_practitioners_within_3_km`  | 0.1031    | 502,665      |
| `postal_code_groceries_within_3_km`              | 0.1023    | 509,653      |


## Strongest Spearman correlations with **median quoted price**


| Feature                                          | Spearman rho | n (pairwise) |
| ------------------------------------------------ | ------------ | ------------ |
| `claim_free_years`                               | -0.5824      | 539,534      |
| `contractor_age`                                 | -0.5293      | 539,534      |
| `vehicle_ownership_duration`                     | -0.2983      | 517,043      |
| `vehicle_value_new`                              | 0.2712       | 536,805      |
| `vehicle_width`                                  | 0.2605       | 273,847      |
| `vehicle_power`                                  | 0.2511       | 538,646      |
| `vehicle_net_weight`                             | 0.2474       | 539,534      |
| `vehicle_net_max_power_electric`                 | 0.2461       | 118,975      |
| `vehicle_gross_weight`                           | 0.2300       | 539,439      |
| `vehicle_nominal_continuous_max_power`           | 0.2288       | 120,642      |
| `vehicle_net_max_power`                          | 0.2199       | 503,532      |
| `vehicle_engine_size`                            | 0.2067       | 503,408      |
| `postal_code_daycares_within_3_km`               | 0.1999       | 516,668      |
| `postal_code_urban_category`                     | -0.1966      | 539,002      |
| `postal_code_address_density`                    | 0.1965       | 539,002      |
| `postal_code_primary_schools_within_3_km`        | 0.1930       | 517,075      |
| `postal_code_supermarkets_within_3_km`           | 0.1918       | 505,416      |
| `postal_code_groceries_within_3_km`              | 0.1909       | 509,653      |
| `postal_code_general_practitioners_within_3_km`  | 0.1884       | 502,665      |
| `postal_code_snackbars_within_3_km`              | 0.1883       | 508,657      |
| `postal_code_after_school_cares_within_3_km`     | 0.1874       | 513,030      |
| `municipality_crimes_per_1000`                   | 0.1858       | 523,880      |
| `postal_code_department_stores_within_10_km`     | 0.1815       | 513,389      |
| `postal_code_secondary_schools_within_5_km`      | 0.1758       | 464,517      |
| `postal_code_secondary_schools_vmbo_within_5_km` | 0.1742       | 462,015      |


## Categorical association with median price (eta-squared)

Eta-squared is the proportion of variance in median price explained between categories (0 to 1).


| Feature                      | eta²   | n (non-null pairs) |
| ---------------------------- | ------ | ------------------ |
| `payment_frequency`          | 0.4107 | 539,534            |
| `vehicle_fuel_type`          | 0.0220 | 539,534            |
| `postal_code_urban_category` | 0.0124 | 539,002            |
| `coverage`                   | 0.0120 | 539,534            |
| `province`                   | 0.0092 | 538,107            |
| `usage`                      |        | 539,534            |


## Strongest Pearson correlations with **quoted price** (long sample, top 25)


| Feature                                              | Pearson r | n (pairwise) |
| ---------------------------------------------------- | --------- | ------------ |
| `claim_free_years`                                   | -0.3433   | 499,994      |
| `contractor_age`                                     | -0.3314   | 499,994      |
| `postal_code_department_stores_within_10_km`         | 0.1975    | 475,658      |
| `postal_code_primary_schools_within_3_km`            | 0.1918    | 479,022      |
| `postal_code_supermarkets_within_3_km`               | 0.1853    | 468,701      |
| `postal_code_secondary_schools_vmbo_within_5_km`     | 0.1851    | 428,709      |
| `postal_code_daycares_within_3_km`                   | 0.1840    | 478,618      |
| `postal_code_secondary_schools_within_5_km`          | 0.1834    | 431,021      |
| `vehicle_ownership_duration`                         | -0.1829   | 480,878      |
| `postal_code_after_school_cares_within_3_km`         | 0.1815    | 475,595      |
| `postal_code_hospitals_excl_clinic_within_10_km`     | 0.1801    | 378,207      |
| `postal_code_hospitals_incl_clinic_within_10_km`     | 0.1792    | 441,652      |
| `postal_code_urban_category`                         | -0.1790   | 499,479      |
| `postal_code_general_practitioners_within_3_km`      | 0.1764    | 466,240      |
| `postal_code_cinemas_within_10_km`                   | 0.1754    | 392,392      |
| `vehicle_value_new`                                  | 0.1753    | 497,752      |
| `postal_code_museums_within_10_km`                   | 0.1731    | 454,645      |
| `postal_code_groceries_within_3_km`                  | 0.1703    | 472,381      |
| `vehicle_net_weight`                                 | 0.1694    | 499,994      |
| `postal_code_performance_venues_within_10_km`        | 0.1668    | 432,700      |
| `postal_code_snackbars_within_3_km`                  | 0.1653    | 471,696      |
| `postal_code_secondary_schools_havo_vwo_within_5_km` | 0.1610    | 400,923      |
| `vehicle_power`                                      | 0.1591    | 499,365      |
| `postal_code_attractions_within_20_km`               | 0.1537    | 479,815      |
| `vehicle_gross_weight`                               | 0.1536    | 499,950      |


## Strongest Spearman correlations with **quoted price** (long sample, top 25)


| Feature                                              | Spearman rho | n (pairwise) |
| ---------------------------------------------------- | ------------ | ------------ |
| `claim_free_years`                                   | -0.5719      | 499,994      |
| `contractor_age`                                     | -0.4654      | 499,994      |
| `vehicle_ownership_duration`                         | -0.2884      | 480,878      |
| `vehicle_net_max_power_electric`                     | 0.2300       | 103,507      |
| `postal_code_daycares_within_3_km`                   | 0.2300       | 478,618      |
| `vehicle_width`                                      | 0.2295       | 250,679      |
| `postal_code_urban_category`                         | -0.2283      | 499,479      |
| `postal_code_address_density`                        | 0.2275       | 499,479      |
| `postal_code_supermarkets_within_3_km`               | 0.2217       | 468,701      |
| `postal_code_primary_schools_within_3_km`            | 0.2213       | 479,022      |
| `postal_code_groceries_within_3_km`                  | 0.2205       | 472,381      |
| `postal_code_general_practitioners_within_3_km`      | 0.2187       | 466,240      |
| `postal_code_snackbars_within_3_km`                  | 0.2185       | 471,696      |
| `vehicle_value_new`                                  | 0.2170       | 497,752      |
| `municipality_crimes_per_1000`                       | 0.2163       | 485,428      |
| `postal_code_after_school_cares_within_3_km`         | 0.2154       | 475,595      |
| `vehicle_nominal_continuous_max_power`               | 0.2120       | 104,934      |
| `postal_code_department_stores_within_10_km`         | 0.2066       | 475,658      |
| `postal_code_restaurants_within_3_km`                | 0.2045       | 474,043      |
| `vehicle_net_weight`                                 | 0.2030       | 499,994      |
| `postal_code_secondary_schools_within_5_km`          | 0.2029       | 431,021      |
| `postal_code_secondary_schools_vmbo_within_5_km`     | 0.2010       | 428,709      |
| `postal_code_secondary_schools_havo_vwo_within_5_km` | 0.1948       | 400,923      |
| `postal_code_performance_venues_within_10_km`        | 0.1927       | 432,700      |
| `postal_code_hospitals_excl_clinic_within_10_km`     | 0.1909       | 378,207      |


## Files

- `reports/tables/block1_correlation_median_price_pearson.csv`
- `reports/tables/block1_correlation_median_price_spearman.csv`
- `reports/tables/block1_correlation_median_price_eta_squared.csv`
- `reports/tables/block1_correlation_long_quotes_pearson.csv`
- `reports/tables/block1_correlation_long_quotes_spearman.csv`

