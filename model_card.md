# Model card: credit risk scorecard

## Overview

| Item | Detail |
|---|---|
| Model | Logistic regression on Weight of Evidence (WoE) features, scaled to points |
| Challenger | LightGBM gradient boosting |
| Target | `TARGET = 1` when the client had late payments on the loan |
| Output | Score (higher = safer), chance of default, risk band A-E, approve/refer decision, top 3 reasons |
| Author | Huzaifa Aslam, December 2026 |
| Status | Portfolio project. Not for real lending decisions. |

## Intended use

To show how a lender could rank loan applicants by risk and explain each decision. It suits learning, teaching and interviews. It must not be used to approve or decline real people.

## Data

- Source: Home Credit Default Risk, `application_train.csv` (Kaggle).
- 307,511 applications, about 8% defaults.
- Split: 70% train, 30% test, stratified by target. LightGBM uses 20% of the training set for early stopping.
- Gender (`CODE_GENDER`) is kept out of the model. It is only used for the fairness check.

## Method

1. Quantile bins per numeric feature, reduced until the default rate moves in one direction. Missing values get their own bin. Rare categories (under 1%) are grouped as OTHER.
2. Features kept if Information Value is 0.02 or more. If two WoE features correlate above 0.70, the weaker one is dropped.
3. Logistic regression on WoE. Any feature with the wrong sign is removed and the model is refitted.
4. Points scaling: 600 points = odds of 50:1, 20 points to double the odds.
5. Cut-off chosen to maximise profit with 1 unit earned per repaid loan and 5 units lost per default.

## Results

<!-- RESULTS_START -->
| Model | Gini | KS | AUC | Brier |
|---|---|---|---|---|
| Logistic scorecard (15 features) | 0.477 | 0.353 | 0.738 | 0.0693 |
| LightGBM (challenger) | 0.524 | 0.385 | 0.762 | 0.0676 |

**Cut-off:** approve if score is **535** or higher. That approves **88%** of applicants and cuts the default rate among approved loans from 8.1% to **5.9%**. Profit per applicant rises from 0.516 (approve everyone) to 0.566 units.

**Stability:** PSI between train and test scores = **0.000** (stable).

**Fairness:** lowest approval-rate ratio between groups is 0.94 for gender and 0.73 for age band (1.00 = equal; below 0.80 is a common warning sign).

| Risk band | Applicants | Default rate | Score range |
|---|---|---|---|
| E (highest risk) | 17,732 | 20.0% | 497 to 543 |
| D | 17,929 | 9.7% | 544 to 561 |
| C | 18,286 | 6.0% | 562 to 575 |
| B | 19,381 | 3.6% | 576 to 590 |
| A (lowest risk) | 18,925 | 1.9% | 591 to 657 |

**Features in the scorecard (by Information Value):**

- Average external credit score (IV 0.605, strong)
- External credit score 3 (IV 0.318, strong)
- External credit score 1 (IV 0.152, medium)
- Years in current job (IV 0.109, medium)
- Occupation (IV 0.074, weak)
- Employer type (IV 0.057, weak)
- Education (IV 0.050, weak)
- Goods price / loan amount (IV 0.043, weak)
- Years since phone change (IV 0.040, weak)
- Years since ID issued (IV 0.036, weak)
- Provided document 3 (IV 0.029, weak)
- Region rating (IV 0.029, weak)
- NAME_FAMILY_STATUS (IV 0.023, weak)
- Loan term (IV 0.021, weak)
- Car age (IV 0.021, weak)
<!-- RESULTS_END -->

## Fairness

Approval rates, good-payer approval rates and default rates are compared by gender and age band at the chosen cut-off (see `reports/fairness.csv`). Age is a model input and younger applicants have higher default rates in this data, so they are approved less often. Any real use would need a legal and policy review of age as a feature, plus checks on other protected characteristics that this data does not hold.

## Explainability

Each applicant's score is a sum of points, one per feature. The app lists the three features where the applicant lost the most points compared with the best band. These work as reason codes for a decline letter.

## Monitoring

Population Stability Index (PSI) compares score distributions. Below 0.1 is stable, 0.1 to 0.25 needs a look, above 0.25 means the population has shifted and the model should be reviewed.

## Limits and risks

- Built on one non-UK lender's historical data. Patterns may not transfer.
- Random split, not a time-based one, so performance on future applicants may be lower.
- Uses only the main application table.
- External scores (`EXT_SOURCE_*`) are strong but their source is not documented.
- Simple profit assumptions. No affordability check.
