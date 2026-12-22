# Explainable credit risk scorecard

A points-based credit scorecard, the kind UK banks and lenders use, built on 307,511 loan applications from the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) data. It turns each applicant into a score, a risk band, an approve/decline decision and the top three reasons behind it.

**[Live app](https://credit-risk-scorecard-huzaifa.streamlit.app/)** · [Model card](model_card.md) · [Data dictionary](docs/data_dictionary.md)

![Profit-based cut-off](reports/figures/05_profit_cutoff.png)

## Why this project

Lenders need models they can explain. A customer who is declined has a right to know why, and regulators expect firms to treat customers fairly. That is why many credit teams still use logistic scorecards rather than black-box models. This project builds one end to end and tests it against a LightGBM challenger.

## What I did

1. **Data pipeline.** Loaded the main application table, fixed a known placeholder (365243 days employed) and built 10 features such as loan-to-income ratio and loan term.
2. **WoE binning and IV.** Split each feature into bins where the default rate moves in one direction. Converted bins to Weight of Evidence. Kept features with Information Value of 0.02 or more and dropped the weaker of any highly correlated pair.
3. **Scorecard.** Fitted logistic regression on WoE values and dropped any feature with the wrong sign. Scaled it so 600 points means odds of 50:1 and every 20 points doubles the odds.
4. **Challenger.** Trained LightGBM on the raw features and explained it with SHAP values.
5. **Validation.** Compared Gini, KS, AUC, Brier score and calibration on a 30% hold-out set.
6. **Decision.** Picked the cut-off that maximises profit, assuming a defaulted loan costs 5 times what a repaid loan earns.
7. **Monitoring and fairness.** Checked score stability with PSI. Compared approval rates by gender and age band. Gender is never a model input.
8. **App.** A Streamlit app scores a new applicant and shows the points lost on each feature.

## Results (test set)

<!-- RESULTS_START -->
| Model | Gini | KS | AUC | Brier |
|---|---|---|---|---|
| Logistic scorecard (15 features) | 0.477 | 0.353 | 0.738 | 0.0693 |
| LightGBM (challenger) | 0.524 | 0.385 | 0.762 | 0.0676 |

**Cut-off:** approve if score is **535** or higher. That approves **88%** of applicants and cuts the default rate among approved loans from 8.1% to **5.9%**. Profit per applicant rises from 0.516 (approve everyone) to 0.566 units.

**Stability:** PSI between train and test scores = **0.000** (stable, as expected with a random split).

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
- "NAME_FAMILY_STATUS": "Family status",
- Loan term (IV 0.021, weak)
- Car age (IV 0.021, weak)
<!-- RESULTS_END -->

![ROC and calibration](reports/figures/04_roc_calibration.png)

![Information Value](reports/figures/02_information_value.png)

## How to run it

```bash
git clone https://github.com/HuzaifaAslam-coder/credit-risk-scorecard.git
cd credit-risk-scorecard
pip install -r requirements.txt

# Option A: download with the Kaggle API (needs ~/.kaggle/kaggle.json and the competition rules accepted)
python run_all.py

# Option B: put application_train.csv in data/raw/ yourself
python run_all.py --skip-download

streamlit run app/streamlit_app.py
```

## Project structure

```
credit-risk-scorecard/
├── app/streamlit_app.py              # scoring app with reason codes
├── src/
│   ├── config.py                     # paths, feature lists, scorecard settings
│   ├── woe.py                        # WoE binning helpers
│   ├── 01_download_data.py           # Kaggle download
│   ├── 02_prepare_data.py            # cleaning, features, train/test split
│   ├── 03_woe_binning.py             # EDA, WoE, IV, feature selection
│   ├── 04_train_models.py            # scorecard + LightGBM, Gini/KS/calibration
│   ├── 05_cutoff_stability_fairness.py
│   └── 06_write_results.py           # fills the results in this README
├── models/                           # scorecard.json, woe_bins.json, lightgbm.txt
├── reports/                          # metrics, tables and figures
├── docs/data_dictionary.md
├── model_card.md
└── run_all.py
```

## Limits

- The data comes from one lender outside the UK. Scores would need rebuilding on UK data before any real use.
- There is no application date, so the split is random rather than over time. A real build would test on a later period.
- Only the main application table is used. The bureau and previous-loan tables would add strength.
- Profit figures use simple ratios, not real interest rates or loss amounts.

## Tools

Python, pandas, scikit-learn, LightGBM, matplotlib, Streamlit.

## Licence

Code: MIT. Data: Home Credit Default Risk on Kaggle, used under the competition rules and not included in this repo.
