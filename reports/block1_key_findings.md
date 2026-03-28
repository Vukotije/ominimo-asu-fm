# Block1 Key Findings

## Dataset Overview

- Rows: `541,292`
- Columns after preprocessing: `166`
- Target columns: `Insurer_A_price, Insurer_B_price, Insurer_C_price, Insurer_D_price, Insurer_E_price, Insurer_F_price, Insurer_G_price, Insurer_H_price, Insurer_I_price, Insurer_J_price, Insurer_K_price`
- Deductible columns: `Insurer_A_deductible, Insurer_B_deductible, Insurer_C_deductible, Insurer_D_deductible, Insurer_E_deductible, Insurer_F_deductible, Insurer_G_deductible, Insurer_H_deductible, Insurer_I_deductible, Insurer_J_deductible, Insurer_K_deductible`

## Data Quality

- The most-missing columns are concentrated in second-driver fields and some location/context attributes.
- `postal_code_houses_owned_by_rental_association_ratio`: missing ratio `100.00%`
- `second_driver_age`: missing ratio `100.00%`
- `second_driver_birthdate`: missing ratio `100.00%`
- `second_driver_claim_free_years`: missing ratio `100.00%`
- `postal_code_houses_built_05_to_15_ratio`: missing ratio `89.32%`
- `postal_code_houses_built_95_to_05_ratio`: missing ratio `87.73%`
- `postal_code_houses_built_85_to_95_ratio`: missing ratio `86.01%`
- `postal_code_houses_built_75_to_85_ratio`: missing ratio `84.53%`
- `postal_code_houses_built_45_to_65_ratio`: missing ratio `83.31%`
- `postal_code_houses_built_65_to_75_ratio`: missing ratio `82.55%`

## Insurer Participation

- Highest quote rate: Insurer `A` at `97.43%`.
- Lowest quote rate: Insurer `H` at `20.95%`.
- See `reports/figures/quote_rate_by_insurer.png` and `reports/figures/quote_rate_by_coverage_and_insurer.png` for coverage-specific differences.

## Price Behavior

- Lowest median price: Insurer `A` at `67.80`.
- Highest median price: Insurer `K` at `97.14`.
- Highest price variability: Insurer `A` with std `115.55`.
- Strongest deductible-price correlation: Insurer `C` with Pearson correlation `0.162`.

## Segment Insights

- `casco`: lowest median price is Insurer `I` at `75.25`, highest is Insurer `H` at `113.47`.
- `limited_casco`: lowest median price is Insurer `I` at `61.21`, highest is Insurer `H` at `129.02`.
- `mtpl`: lowest median price is Insurer `C` at `62.96`, highest is Insurer `K` at `104.16`.
- Additional segment summaries are saved in `reports/tables/segment_summary_*.csv` for claim-free years, driver age, vehicle age, vehicle value, mileage, and urban category.

## Modeling Implications

- Keep insurer targets separate because quote rates and price distributions differ materially across insurers.
- Keep deductible columns as insurer-specific inputs; at least some insurers show a meaningful deductible-price relationship.
- Preserve nullable target prices because null means `no quote`, not zero price.

## Presentation-Ready Takeaways

- Competitors differ both in how often they quote and in the level and spread of their premiums.
- Coverage, claim history, driver age, vehicle value, and mileage should be among the first segment dimensions shown in slides.
- The generated figures provide a clean first pass for both model planning and the strategy narrative.
