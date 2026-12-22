# Data dictionary

Source: `application_train.csv` from the Kaggle Home Credit Default Risk competition. One row per loan application.

## Target and ID

| Column | Meaning |
|---|---|
| `SK_ID_CURR` | Application ID |
| `TARGET` | 1 = client had payment difficulties (late payment over X days on at least one of the first Y instalments), 0 = all other cases |

## Raw features used

| Column | Type | Meaning |
|---|---|---|
| `EXT_SOURCE_1/2/3` | numeric 0-1 | Normalised scores from external data sources (higher = safer) |
| `DAYS_BIRTH` | numeric | Age in days before the application (negative) |
| `DAYS_EMPLOYED` | numeric | Days in current job before the application (negative). 365243 = placeholder |
| `DAYS_ID_PUBLISH` | numeric | Days since the ID document was changed |
| `DAYS_REGISTRATION` | numeric | Days since the registration was changed |
| `DAYS_LAST_PHONE_CHANGE` | numeric | Days since the phone was changed |
| `AMT_INCOME_TOTAL` | numeric | Yearly income |
| `AMT_CREDIT` | numeric | Loan amount |
| `AMT_ANNUITY` | numeric | Loan annuity (yearly repayment) |
| `AMT_GOODS_PRICE` | numeric | Price of the goods the loan is for |
| `CNT_CHILDREN` | numeric | Number of children |
| `CNT_FAM_MEMBERS` | numeric | Family size |
| `OWN_CAR_AGE` | numeric | Age of the client's car |
| `REGION_RATING_CLIENT` | numeric 1-3 | Lender's rating of the client's region |
| `REGION_POPULATION_RELATIVE` | numeric | Normalised population of the region |
| `AMT_REQ_CREDIT_BUREAU_YEAR` | numeric | Credit bureau enquiries in the year before the application |
| `DEF_30_CNT_SOCIAL_CIRCLE` | numeric | Observations of the client's social circle defaulting by 30 days |
| `FLAG_DOCUMENT_3` | 0/1 | Client provided document 3 |
| `NAME_CONTRACT_TYPE` | category | Cash or revolving loan |
| `FLAG_OWN_CAR` | Y/N | Owns a car |
| `FLAG_OWN_REALTY` | Y/N | Owns a house or flat |
| `NAME_INCOME_TYPE` | category | Working, pensioner, commercial associate, etc. |
| `NAME_EDUCATION_TYPE` | category | Highest education level |
| `NAME_FAMILY_STATUS` | category | Married, single, etc. |
| `NAME_HOUSING_TYPE` | category | Housing situation |
| `OCCUPATION_TYPE` | category | Job type |
| `ORGANIZATION_TYPE` | category | Employer type (`XNA` recoded to MISSING) |
| `CODE_GENDER` | category | **Fairness check only. Not a model input.** |

## Engineered features

| Feature | Formula | Why |
|---|---|---|
| `AGE_YEARS` | -DAYS_BIRTH / 365.25 | Easier to read |
| `YEARS_EMPLOYED` | -DAYS_EMPLOYED / 365.25 (placeholder set to missing) | Job stability |
| `EMPLOYED_ANOMALY` | 1 if DAYS_EMPLOYED = 365243 | Flags pensioners and people with no job record |
| `YEARS_ID_PUBLISH` | -DAYS_ID_PUBLISH / 365.25 | Recent ID changes can signal risk |
| `YEARS_LAST_PHONE_CHANGE` | -DAYS_LAST_PHONE_CHANGE / 365.25 | Recent phone changes can signal risk |
| `CREDIT_INCOME_RATIO` | AMT_CREDIT / AMT_INCOME_TOTAL | Size of the loan against income |
| `ANNUITY_INCOME_RATIO` | AMT_ANNUITY / AMT_INCOME_TOTAL | Share of income going on repayments |
| `CREDIT_TERM_MONTHS` | AMT_CREDIT / AMT_ANNUITY × 12 | Rough loan length |
| `GOODS_CREDIT_RATIO` | AMT_GOODS_PRICE / AMT_CREDIT | Below 1 means borrowing more than the goods cost |
| `EXT_SOURCE_MEAN` | Mean of the three external scores | Combines the strongest signals |
