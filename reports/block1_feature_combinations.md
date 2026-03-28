# Block 1 — Most impactful feature combinations for price

Method:

- Target is `median_quoted_price` per quote (median of available `Insurer_*_price` values).
- Single-feature impact uses eta-squared (`eta²`) versus target.
- Pair impact uses eta-squared of the joint bucket `feature_a | feature_b` versus target.
- `synergy_over_best_single` = `eta²(pair) - max(eta²(feature_a), eta²(feature_b))`.
- Minimum rows for pair evaluation: `50,000`; minimum rows for segment details: `2,000`.
- Overall average median quoted price: `114.46`.

## Strongest single features (eta²)

| Feature | eta² | n |
| --- | ---: | ---: |
| `payment_frequency` | 0.4107 | 539,534 |
| `contractor_age_bin` | 0.1182 | 539,534 |
| `claim_free_years_bin` | 0.0878 | 539,534 |
| `vehicle_value_new_bin` | 0.0314 | 536,805 |
| `vehicle_fuel_type` | 0.0220 | 539,534 |
| `vehicle_age_bin` | 0.0148 | 538,060 |
| `postal_code_urban_category` | 0.0124 | 539,002 |
| `coverage` | 0.0120 | 539,534 |
| `province` | 0.0092 | 538,107 |
| `vehicle_planned_annual_mileage_bin` | 0.0026 | 539,534 |

## Top 25 combinations by absolute pair impact (eta²)

| Combination | pair eta² | best single eta² | synergy over best single | n |
| --- | ---: | ---: | ---: | ---: |
| `payment_frequency` + `contractor_age_bin` | 0.6014 | 0.4107 | 0.1907 | 539,534 |
| `payment_frequency` + `claim_free_years_bin` | 0.5762 | 0.4107 | 0.1656 | 539,534 |
| `payment_frequency` + `vehicle_value_new_bin` | 0.4650 | 0.4107 | 0.0544 | 536,805 |
| `payment_frequency` + `vehicle_fuel_type` | 0.4482 | 0.4107 | 0.0375 | 539,534 |
| `payment_frequency` + `vehicle_age_bin` | 0.4356 | 0.4107 | 0.0249 | 538,060 |
| `payment_frequency` + `postal_code_urban_category` | 0.4337 | 0.4107 | 0.0230 | 539,002 |
| `payment_frequency` + `coverage` | 0.4279 | 0.4107 | 0.0173 | 539,534 |
| `payment_frequency` + `province` | 0.4237 | 0.4107 | 0.0130 | 538,107 |
| `payment_frequency` + `vehicle_planned_annual_mileage_bin` | 0.4196 | 0.4107 | 0.0090 | 539,534 |
| `contractor_age_bin` + `vehicle_fuel_type` | 0.1714 | 0.1182 | 0.0532 | 539,534 |
| `contractor_age_bin` + `vehicle_value_new_bin` | 0.1660 | 0.1182 | 0.0477 | 536,805 |
| `coverage` + `contractor_age_bin` | 0.1627 | 0.1182 | 0.0445 | 539,534 |
| `contractor_age_bin` + `vehicle_age_bin` | 0.1577 | 0.1182 | 0.0395 | 538,060 |
| `claim_free_years_bin` + `contractor_age_bin` | 0.1449 | 0.1182 | 0.0266 | 539,534 |
| `claim_free_years_bin` + `vehicle_value_new_bin` | 0.1446 | 0.0878 | 0.0568 | 536,805 |
| `coverage` + `claim_free_years_bin` | 0.1396 | 0.0878 | 0.0518 | 539,534 |
| `contractor_age_bin` + `postal_code_urban_category` | 0.1377 | 0.1182 | 0.0194 | 539,002 |
| `contractor_age_bin` + `province` | 0.1340 | 0.1182 | 0.0158 | 538,107 |
| `claim_free_years_bin` + `vehicle_fuel_type` | 0.1336 | 0.0878 | 0.0458 | 539,534 |
| `claim_free_years_bin` + `vehicle_age_bin` | 0.1234 | 0.0878 | 0.0356 | 538,060 |
| `contractor_age_bin` + `vehicle_planned_annual_mileage_bin` | 0.1222 | 0.1182 | 0.0039 | 539,534 |
| `claim_free_years_bin` + `province` | 0.0977 | 0.0878 | 0.0099 | 538,107 |
| `claim_free_years_bin` + `postal_code_urban_category` | 0.0968 | 0.0878 | 0.0090 | 539,002 |
| `claim_free_years_bin` + `vehicle_planned_annual_mileage_bin` | 0.0915 | 0.0878 | 0.0037 | 539,534 |
| `vehicle_value_new_bin` + `postal_code_urban_category` | 0.0466 | 0.0314 | 0.0152 | 536,275 |

## Top 25 combinations by synergy over best single

| Combination | pair eta² | best single eta² | synergy over best single | n |
| --- | ---: | ---: | ---: | ---: |
| `payment_frequency` + `contractor_age_bin` | 0.6014 | 0.4107 | 0.1907 | 539,534 |
| `payment_frequency` + `claim_free_years_bin` | 0.5762 | 0.4107 | 0.1656 | 539,534 |
| `claim_free_years_bin` + `vehicle_value_new_bin` | 0.1446 | 0.0878 | 0.0568 | 536,805 |
| `payment_frequency` + `vehicle_value_new_bin` | 0.4650 | 0.4107 | 0.0544 | 536,805 |
| `contractor_age_bin` + `vehicle_fuel_type` | 0.1714 | 0.1182 | 0.0532 | 539,534 |
| `coverage` + `claim_free_years_bin` | 0.1396 | 0.0878 | 0.0518 | 539,534 |
| `contractor_age_bin` + `vehicle_value_new_bin` | 0.1660 | 0.1182 | 0.0477 | 536,805 |
| `claim_free_years_bin` + `vehicle_fuel_type` | 0.1336 | 0.0878 | 0.0458 | 539,534 |
| `coverage` + `contractor_age_bin` | 0.1627 | 0.1182 | 0.0445 | 539,534 |
| `contractor_age_bin` + `vehicle_age_bin` | 0.1577 | 0.1182 | 0.0395 | 538,060 |
| `payment_frequency` + `vehicle_fuel_type` | 0.4482 | 0.4107 | 0.0375 | 539,534 |
| `claim_free_years_bin` + `vehicle_age_bin` | 0.1234 | 0.0878 | 0.0356 | 538,060 |
| `claim_free_years_bin` + `contractor_age_bin` | 0.1449 | 0.1182 | 0.0266 | 539,534 |
| `payment_frequency` + `vehicle_age_bin` | 0.4356 | 0.4107 | 0.0249 | 538,060 |
| `payment_frequency` + `postal_code_urban_category` | 0.4337 | 0.4107 | 0.0230 | 539,002 |
| `contractor_age_bin` + `postal_code_urban_category` | 0.1377 | 0.1182 | 0.0194 | 539,002 |
| `payment_frequency` + `coverage` | 0.4279 | 0.4107 | 0.0173 | 539,534 |
| `contractor_age_bin` + `province` | 0.1340 | 0.1182 | 0.0158 | 538,107 |
| `vehicle_value_new_bin` + `postal_code_urban_category` | 0.0466 | 0.0314 | 0.0152 | 536,275 |
| `vehicle_age_bin` + `postal_code_urban_category` | 0.0298 | 0.0148 | 0.0150 | 537,528 |
| `coverage` + `postal_code_urban_category` | 0.0273 | 0.0124 | 0.0149 | 539,002 |
| `vehicle_fuel_type` + `postal_code_urban_category` | 0.0366 | 0.0220 | 0.0146 | 539,002 |
| `payment_frequency` + `province` | 0.4237 | 0.4107 | 0.0130 | 538,107 |
| `vehicle_value_new_bin` + `province` | 0.0423 | 0.0314 | 0.0109 | 535,395 |
| `vehicle_age_bin` + `province` | 0.0252 | 0.0148 | 0.0104 | 536,638 |

## Top combinations excluding `payment_frequency`

| Combination | pair eta² | best single eta² | synergy over best single | n |
| --- | ---: | ---: | ---: | ---: |
| `contractor_age_bin` + `vehicle_fuel_type` | 0.1714 | 0.1182 | 0.0532 | 539,534 |
| `contractor_age_bin` + `vehicle_value_new_bin` | 0.1660 | 0.1182 | 0.0477 | 536,805 |
| `coverage` + `contractor_age_bin` | 0.1627 | 0.1182 | 0.0445 | 539,534 |
| `contractor_age_bin` + `vehicle_age_bin` | 0.1577 | 0.1182 | 0.0395 | 538,060 |
| `claim_free_years_bin` + `contractor_age_bin` | 0.1449 | 0.1182 | 0.0266 | 539,534 |
| `claim_free_years_bin` + `vehicle_value_new_bin` | 0.1446 | 0.0878 | 0.0568 | 536,805 |
| `coverage` + `claim_free_years_bin` | 0.1396 | 0.0878 | 0.0518 | 539,534 |
| `contractor_age_bin` + `postal_code_urban_category` | 0.1377 | 0.1182 | 0.0194 | 539,002 |
| `contractor_age_bin` + `province` | 0.1340 | 0.1182 | 0.0158 | 538,107 |
| `claim_free_years_bin` + `vehicle_fuel_type` | 0.1336 | 0.0878 | 0.0458 | 539,534 |
| `claim_free_years_bin` + `vehicle_age_bin` | 0.1234 | 0.0878 | 0.0356 | 538,060 |
| `contractor_age_bin` + `vehicle_planned_annual_mileage_bin` | 0.1222 | 0.1182 | 0.0039 | 539,534 |
| `claim_free_years_bin` + `province` | 0.0977 | 0.0878 | 0.0099 | 538,107 |
| `claim_free_years_bin` + `postal_code_urban_category` | 0.0968 | 0.0878 | 0.0090 | 539,002 |
| `claim_free_years_bin` + `vehicle_planned_annual_mileage_bin` | 0.0915 | 0.0878 | 0.0037 | 539,534 |

## Most extreme high/low price segments within top-synergy pairs

| Combination | Feature A value | Feature B value | n | avg price | delta vs pair overall | lift |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `payment_frequency` + `contractor_age_bin` | `yearly` | `25-34` | 2,074 | 706.78 | +592.32 | +517.5% |
| `payment_frequency` + `contractor_age_bin` | `yearly` | `35-44` | 2,207 | 632.37 | +517.91 | +452.5% |
| `payment_frequency` + `contractor_age_bin` | `monthly` | `18-24` | 115,724 | 186.04 | +71.58 | +62.5% |
| `payment_frequency` + `contractor_age_bin` | `monthly` | `25-34` | 161,312 | 93.68 | -20.79 | -18.2% |
| `payment_frequency` + `contractor_age_bin` | `monthly` | `35-44` | 97,177 | 76.78 | -37.69 | -32.9% |
| `payment_frequency` + `contractor_age_bin` | `monthly` | `55-64` | 50,951 | 67.05 | -47.41 | -41.4% |
| `payment_frequency` + `contractor_age_bin` | `monthly` | `65+` | 40,215 | 70.04 | -44.42 | -38.8% |
| `payment_frequency` + `contractor_age_bin` | `monthly` | `45-54` | 64,413 | 74.91 | -39.55 | -34.6% |
| `payment_frequency` + `claim_free_years_bin` | `yearly` | `16+` | 3,223 | 510.03 | +395.57 | +345.6% |
| `payment_frequency` + `claim_free_years_bin` | `monthly` | `0` | 158,106 | 152.75 | +38.29 | +33.5% |
| `payment_frequency` + `claim_free_years_bin` | `monthly` | `<0` | 6,052 | 144.82 | +30.36 | +26.5% |
| `payment_frequency` + `claim_free_years_bin` | `monthly` | `1-2` | 91,029 | 121.57 | +7.11 | +6.2% |
| `payment_frequency` + `claim_free_years_bin` | `monthly` | `3-5` | 88,894 | 87.62 | -26.85 | -23.5% |
| `payment_frequency` + `claim_free_years_bin` | `monthly` | `16+` | 65,903 | 56.42 | -58.05 | -50.7% |
| `payment_frequency` + `claim_free_years_bin` | `monthly` | `11-15` | 42,670 | 60.19 | -54.27 | -47.4% |
| `payment_frequency` + `claim_free_years_bin` | `monthly` | `6-10` | 77,138 | 64.71 | -49.75 | -43.5% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `0` | `Q5` | 20,778 | 219.88 | +105.42 | +92.1% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `1-2` | `Q5` | 15,924 | 189.60 | +75.14 | +65.6% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `0` | `Q4` | 26,168 | 186.21 | +71.74 | +62.7% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `0` | `Q3` | 30,901 | 154.79 | +40.32 | +35.2% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `3-5` | `Q5` | 19,100 | 147.29 | +32.83 | +28.7% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `16+` | `Q1` | 8,606 | 43.47 | -70.99 | -62.0% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `11-15` | `Q1` | 5,650 | 43.62 | -70.85 | -61.9% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `6-10` | `Q1` | 12,254 | 45.24 | -69.22 | -60.5% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `11-15` | `Q2` | 6,514 | 54.22 | -60.25 | -52.6% |
| `claim_free_years_bin` + `vehicle_value_new_bin` | `6-10` | `Q2` | 13,463 | 54.50 | -59.97 | -52.4% |
| `payment_frequency` + `vehicle_value_new_bin` | `yearly` | `Q5` | 2,114 | 951.16 | +836.70 | +731.0% |
| `payment_frequency` + `vehicle_value_new_bin` | `yearly` | `Q4` | 2,217 | 715.08 | +600.61 | +524.7% |
| `payment_frequency` + `vehicle_value_new_bin` | `monthly` | `Q5` | 105,182 | 135.74 | +21.27 | +18.6% |
| `payment_frequency` + `vehicle_value_new_bin` | `monthly` | `Q4` | 105,000 | 110.84 | -3.63 | -3.2% |
| `payment_frequency` + `vehicle_value_new_bin` | `monthly` | `Q2` | 105,647 | 93.70 | -20.76 | -18.1% |
| `payment_frequency` + `vehicle_value_new_bin` | `monthly` | `Q1` | 105,871 | 87.10 | -27.37 | -23.9% |
| `payment_frequency` + `vehicle_value_new_bin` | `monthly` | `Q3` | 105,380 | 93.30 | -21.17 | -18.5% |
| `contractor_age_bin` + `vehicle_fuel_type` | `18-24` | `petrol_electric_hybrid` | 6,794 | 278.04 | +163.58 | +142.9% |
| `contractor_age_bin` + `vehicle_fuel_type` | `18-24` | `diesel` | 4,649 | 262.11 | +147.65 | +129.0% |
| `contractor_age_bin` + `vehicle_fuel_type` | `18-24` | `petrol` | 102,057 | 180.68 | +66.22 | +57.9% |
| `contractor_age_bin` + `vehicle_fuel_type` | `25-34` | `electric` | 8,923 | 169.45 | +54.99 | +48.0% |
| `contractor_age_bin` + `vehicle_fuel_type` | `25-34` | `petrol_electric_hybrid` | 19,857 | 152.75 | +38.29 | +33.4% |
| `contractor_age_bin` + `vehicle_fuel_type` | `55-64` | `petrol` | 32,406 | 64.74 | -49.73 | -43.4% |
| `contractor_age_bin` + `vehicle_fuel_type` | `45-54` | `petrol` | 43,065 | 69.28 | -45.18 | -39.5% |
| `contractor_age_bin` + `vehicle_fuel_type` | `35-44` | `petrol` | 64,490 | 69.89 | -44.57 | -38.9% |
| `contractor_age_bin` + `vehicle_fuel_type` | `65+` | `petrol` | 25,393 | 72.70 | -41.76 | -36.5% |
| `contractor_age_bin` + `vehicle_fuel_type` | `25-34` | `petrol` | 125,582 | 87.16 | -27.30 | -23.9% |
| `coverage` + `claim_free_years_bin` | `casco` | `0` | 26,918 | 211.46 | +97.00 | +84.7% |
| `coverage` + `claim_free_years_bin` | `casco` | `1-2` | 16,138 | 190.23 | +75.77 | +66.2% |
| `coverage` + `claim_free_years_bin` | `limited_casco` | `0` | 69,567 | 163.87 | +49.41 | +43.2% |
| `coverage` + `claim_free_years_bin` | `limited_casco` | `<0` | 2,693 | 158.96 | +44.50 | +38.9% |
| `coverage` + `claim_free_years_bin` | `casco` | `3-5` | 21,762 | 152.19 | +37.73 | +33.0% |
| `coverage` + `claim_free_years_bin` | `mtpl` | `6-10` | 16,140 | 48.93 | -65.54 | -57.3% |
| `coverage` + `claim_free_years_bin` | `limited_casco` | `11-15` | 17,565 | 49.27 | -65.19 | -57.0% |
| `coverage` + `claim_free_years_bin` | `limited_casco` | `16+` | 26,934 | 50.45 | -64.01 | -55.9% |
| `coverage` + `claim_free_years_bin` | `limited_casco` | `6-10` | 34,102 | 59.89 | -54.57 | -47.7% |
| `coverage` + `claim_free_years_bin` | `mtpl` | `3-5` | 26,123 | 67.32 | -47.15 | -41.2% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `18-24` | `Q5` | 16,760 | 243.40 | +128.93 | +112.6% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `18-24` | `Q4` | 20,287 | 210.29 | +95.83 | +83.7% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `18-24` | `Q3` | 21,273 | 189.66 | +75.19 | +65.7% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `18-24` | `Q2` | 26,816 | 179.34 | +64.88 | +56.7% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `18-24` | `Q1` | 30,024 | 163.72 | +49.26 | +43.0% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `55-64` | `Q1` | 8,012 | 54.33 | -60.14 | -52.5% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `45-54` | `Q1` | 10,518 | 58.12 | -56.34 | -49.2% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `65+` | `Q1` | 5,659 | 58.94 | -55.53 | -48.5% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `35-44` | `Q1` | 15,079 | 60.09 | -54.38 | -47.5% |
| `contractor_age_bin` + `vehicle_value_new_bin` | `55-64` | `Q2` | 8,543 | 61.10 | -53.37 | -46.6% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `0` | `electric` | 6,276 | 221.30 | +106.83 | +93.3% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `0` | `diesel` | 5,349 | 218.46 | +104.00 | +90.9% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `0` | `petrol_electric_hybrid` | 14,256 | 210.84 | +96.38 | +84.2% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `1-2` | `electric` | 4,293 | 184.68 | +70.22 | +61.3% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `1-2` | `petrol_electric_hybrid` | 10,774 | 178.23 | +63.77 | +55.7% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `6-10` | `petrol` | 51,890 | 57.41 | -57.05 | -49.8% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `16+` | `petrol` | 40,907 | 58.88 | -55.58 | -48.6% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `11-15` | `petrol` | 26,767 | 60.15 | -54.32 | -47.5% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `3-5` | `petrol` | 64,705 | 79.45 | -35.01 | -30.6% |
| `claim_free_years_bin` + `vehicle_fuel_type` | `11-15` | `diesel` | 2,570 | 80.82 | -33.65 | -29.4% |
| `coverage` + `contractor_age_bin` | `casco` | `18-24` | 13,142 | 248.50 | +134.04 | +117.1% |
| `coverage` + `contractor_age_bin` | `limited_casco` | `18-24` | 60,386 | 194.25 | +79.78 | +69.7% |
| `coverage` + `contractor_age_bin` | `mtpl` | `18-24` | 42,679 | 170.78 | +56.31 | +49.2% |
| `coverage` + `contractor_age_bin` | `casco` | `25-34` | 37,850 | 154.50 | +40.04 | +35.0% |
| `coverage` + `contractor_age_bin` | `casco` | `35-44` | 36,992 | 120.41 | +5.95 | +5.2% |
| `coverage` + `contractor_age_bin` | `limited_casco` | `55-64` | 20,049 | 60.22 | -54.24 | -47.4% |
| `coverage` + `contractor_age_bin` | `limited_casco` | `65+` | 15,319 | 66.19 | -48.27 | -42.2% |
| `coverage` + `contractor_age_bin` | `mtpl` | `35-44` | 18,795 | 67.78 | -46.68 | -40.8% |
| `coverage` + `contractor_age_bin` | `limited_casco` | `45-54` | 28,841 | 68.32 | -46.14 | -40.3% |
| `coverage` + `contractor_age_bin` | `mtpl` | `55-64` | 6,799 | 69.97 | -44.49 | -38.9% |
| `contractor_age_bin` + `vehicle_age_bin` | `18-24` | `0-3` | 3,868 | 277.07 | +162.66 | +142.2% |
| `contractor_age_bin` + `vehicle_age_bin` | `18-24` | `4-7` | 18,439 | 204.93 | +90.52 | +79.1% |
| `contractor_age_bin` + `vehicle_age_bin` | `18-24` | `13-20` | 50,654 | 191.20 | +76.79 | +67.1% |
| `contractor_age_bin` + `vehicle_age_bin` | `18-24` | `21+` | 15,172 | 185.06 | +70.65 | +61.7% |
| `contractor_age_bin` + `vehicle_age_bin` | `18-24` | `8-12` | 28,062 | 175.97 | +61.56 | +53.8% |
| `contractor_age_bin` + `vehicle_age_bin` | `55-64` | `13-20` | 13,737 | 62.82 | -51.58 | -45.1% |
| `contractor_age_bin` + `vehicle_age_bin` | `55-64` | `21+` | 2,919 | 63.66 | -50.75 | -44.4% |
| `contractor_age_bin` + `vehicle_age_bin` | `45-54` | `21+` | 3,811 | 64.20 | -50.21 | -43.9% |
| `contractor_age_bin` + `vehicle_age_bin` | `55-64` | `8-12` | 11,035 | 64.54 | -49.87 | -43.6% |
| `contractor_age_bin` + `vehicle_age_bin` | `45-54` | `13-20` | 20,926 | 67.12 | -47.29 | -41.3% |

## Files

- `reports/tables/block1_combo_single_feature_impact.csv`
- `reports/tables/block1_combo_pair_impact.csv`
- `reports/tables/block1_combo_top_segments.csv`
