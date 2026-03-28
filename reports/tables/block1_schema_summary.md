# Block1 Schema Summary

- Source file: `/home/relja/ominimo-hack/ominimo-asu-fm/data/block1.csv`
- Rows: `541,292`
- Columns: `155`
- Duplicate `quote_id` rows: `0`
- Target price columns: `11`
- Deductible columns: `11`

## Column Groups

- `identifier`: `1`
- `insurer_deductible`: `11`
- `raw_feature`: `132`
- `target_price`: `11`

## Logical Types

- `boolean_like`: `7`
- `categorical`: `7`
- `date_like`: `7`
- `numeric`: `130`
- `string_high_cardinality`: `4`

## Target Columns

- Prices: `Insurer_A_price, Insurer_B_price, Insurer_C_price, Insurer_D_price, Insurer_E_price, Insurer_F_price, Insurer_G_price, Insurer_H_price, Insurer_I_price, Insurer_J_price, Insurer_K_price`
- Deductibles: `Insurer_A_deductible, Insurer_B_deductible, Insurer_C_deductible, Insurer_D_deductible, Insurer_E_deductible, Insurer_F_deductible, Insurer_G_deductible, Insurer_H_deductible, Insurer_I_deductible, Insurer_J_deductible, Insurer_K_deductible`

## Notes

- Date-like columns are intentionally read as strings first and parsed in preprocessing.
- Missing `Insurer_*_price` values represent `no quote` and should stay missing.
