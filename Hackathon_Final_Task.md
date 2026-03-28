# HACKATHON CHALLENGE
## Insurance Market Reverse Engineering
**28.03.2026 — 29.03.2026**

---

## The Scenario

You have just joined the data science team of a new insurer preparing to enter the car insurance market. To compete effectively, you need to understand how existing players price their policies without access to their internal models.

**Your mission: reverse-engineer the pricing strategies of real market competitors using only their quoted prices (prices = premiums) and the customer and vehicle data behind them.**

---

## The Challenge

### Part 1 — Predictive Modeling

Build machine learning models that simulate each competitor's pricing logic. You will predict what price Insurers A through K would quote for any given row, which we call an **insurance profile**.

Predictions are evaluated on **Mean Absolute Error (MAE)** — the closer your predicted prices are to the actual competitor quotes, the better.

### Part 2 — Strategic Insight

Numbers alone do not win markets. Beyond your models, you will need to tell a story:

- Which competitors are overpricing/underpricing certain customer segments?
- Who is targeting which drivers, high-value vehicles, or urban areas — and what segments are they avoiding?
- Where are the gaps in the market a new insurer could exploit?
- Open-ended: everything you find in the data and think is meaningful should be showcased.

Your team will present a **market positioning recommendation**: how should your new insurer price itself to gain market share, and what would your pricing strategy look like.

---

## The Data

You will receive **three data blocks**, all sourced from a real insurance comparison platform:

| Block   | Contents                              | Purpose                                    |
|---------|---------------------------------------|--------------------------------------------|
| Block 1 | Profiles + competitor prices (4 weeks)| Training data — build your models here     |
| Block 2 | Profiles, no prices (week 5)          | Public leaderboard — submit predictions here |
| Block 3 | Profiles, no prices (week 6)          | Private leaderboard — used for final rankings |

After submitting predictions for Block 2, you will receive **instant feedback** on your MAE score via the live leaderboard. Block 3 results are revealed only at the end of the hackathon.

---

## Understanding the Dataset

**One row = one insurance quote request.** Each record represents a single profile visiting the comparison platform and requesting a quotation. For that profile, you can see what price each competitor offered.

Not every insurer quotes every profile — a missing price means the insurer declined to offer a quote for that particular combination of driver, vehicle, and coverage. The features describing that profile (driver, vehicle, location) are the same across all competitors; only the prices and deductibles differ.

For each insurer, two columns are provided:
- **price** — the quoted premium
- **deductible** — the excess amount the customer would pay in case of a claim (insurer-specific)

In Block 1 (training), both columns are included. In Blocks 2 and 3 (test), deductible columns are present but price columns are removed — those are what you need to predict.

> **Important:** Please ignore missing prices. Do not fill them with 0.

The data is real, and real data is messy. Expect missing values, edge cases, and the occasional surprising entry. Handling this gracefully is part of the challenge.

---

## The Features

### Coverage & Policy

- Coverage type: `mtpl` (third-party liability only), `limited_casco` (third-party + limited own damage), or `casco` (all-risk / full coverage)
- Payment frequency
- Number of claim-free years

A **claim** in motor insurance is when you ask your insurer to cover costs after an incident. Depending on coverage type, the insurer may pay for your own damage (Casco) or damage you caused to others (MTPL).

**Bonus Malus system:** claim-free years can be negative. Each newly reported claim results in a penalty of −5 claim-free years. A driver with 3 claim-free years who files a claim drops to −2. The more negative, the worse the claims history.

### Driver Profile

- Date of birth of the primary contractor
- Whether the driver is also the vehicle owner
- Intended annual mileage
- Usage type (private, business, etc.)
- Second driver (if registered): date of birth and claim-free years

### Vehicle Characteristics

**Physical attributes:** make, model, fuel type, engine size, power output, weight, dimensions (length, width, height), number of doors, seats, wheels, and cylinders, primary color, estimated new value.

**Administrative attributes:** first registration date (globally and in-market), vehicle age, years since first in-market registration, odometer readings and verdicts, inspection report details (date, expiry date, number of deficiencies).

**Binary flags:** imported, imported within last 12 months, open recall, marked for export, registered as taxi.

### Location & Regional Context

Each profile is linked to a 2-digit postal code region, an anonymized municipality, and an anonymized province. Area-level statistics derived from national data are also included:

- **Demographics:** population size, age group ratios, household composition, average household size
- **Housing:** urban category, average property value
- **Crime & socioeconomics:** crimes per 1,000 inhabitants
- **Proximity to amenities:** distances to and counts of hospitals, schools, train stations
- **Geography:** distance to national border, latitude, longitude

---

## Scoring

Submissions are evaluated using **Mean Absolute Error (MAE)**. For each insurer *k*, MAE is computed over the *n_k* rows where that insurer actually provided a quote:

$$\text{MAE}_k = \frac{1}{n_k} \sum_{i=1}^{n_k} |y_{i,k} - \hat{y}_{i,k}|$$

Rows where the insurer did not quote (null prices) are **excluded** from scoring.

The overall leaderboard score is a **single pooled MAE** across all eleven insurers:

$$\text{MAE}_{\text{overall}} = \frac{1}{\sum_k n_k} \sum_k \sum_{i=1}^{n_k} |y_{i,k} - \hat{y}_{i,k}|$$

**Lower is better.**

---

## Submission Format

Prediction file must be a **CSV** with the following columns:

```
quote_id; Insurer_A_price; Insurer_B_price; Insurer_C_price; Insurer_D_price;
Insurer_E_price; Insurer_F_price; Insurer_G_price; Insurer_H_price;
Insurer_I_price; Insurer_J_price; Insurer_K_price
```

- Each row must correspond to a `quote_id` from the test block
- Submit a predicted price for **every row and every insurer**
- The scoring system will automatically ignore predictions for rows where the insurer did not actually quote
- **Separator:** `;` | **Decimal:** `.` | Include headers

---

## Deliverables

1. Prediction files for Block 2 (submitted during the hackathon) and Block 3 (submitted before the final deadline)
2. A short presentation covering your modeling approach and strategic market insights

---

## Final Scoring

| Component              | Weight |
|------------------------|--------|
| MAE (model precision)  | 60%    |
| Presentation to jury   | 40%    |

MAE points: lowest MAE = 60 points, each subsequent rank receives one fewer (60, 59, 58, …).

### Presentation Criteria

| Criterion                          | Max Points |
|------------------------------------|------------|
| Problem Understanding              | 9          |
| Presentation Quality & Teamwork    | 9          |
| Innovation & Creativity            | 8          |
| Methodology & Technical Approach   | 7          |
| Applicability & Feasibility        | 7          |

- **5 minutes** for presentation + **2 minutes** Q&A from jury
- Teams split into two groups, each presenting before a designated jury panel
- Jury members score independently; final pitching score = average across jury members
- Top 2 teams from each group advance to a **final round** before the full jury

---

*Good luck, and may the best insurer win!*
