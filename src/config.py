"""Shared settings for the credit risk scorecard pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

RAW_FILE = RAW_DIR / "application_train.csv"
TRAIN_FILE = PROCESSED_DIR / "train.parquet"
TEST_FILE = PROCESSED_DIR / "test.parquet"

ID_COL = "SK_ID_CURR"
TARGET = "TARGET"          # 1 = client had payment difficulties (bad), 0 = good
RANDOM_STATE = 42
TEST_SIZE = 0.30

# Columns kept from application_train.csv (a focused, explainable set)
NUMERIC_RAW = [
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "AMT_GOODS_PRICE", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "OWN_CAR_AGE",
    "REGION_RATING_CLIENT", "REGION_POPULATION_RELATIVE",
    "AMT_REQ_CREDIT_BUREAU_YEAR", "DEF_30_CNT_SOCIAL_CIRCLE", "FLAG_DOCUMENT_3",
]
CATEGORICAL_RAW = [
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
]
# Used ONLY for the fairness check, never as a model input
PROTECTED = ["CODE_GENDER"]

# Engineered features (built in 02_prepare_data.py)
ENGINEERED = [
    "AGE_YEARS", "YEARS_EMPLOYED", "EMPLOYED_ANOMALY", "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO", "CREDIT_TERM_MONTHS", "GOODS_CREDIT_RATIO",
    "EXT_SOURCE_MEAN", "YEARS_ID_PUBLISH", "YEARS_LAST_PHONE_CHANGE",
]
# Raw DAYS_* columns are replaced by their YEARS_* versions
DROP_AFTER_FE = ["DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH",
                 "DAYS_LAST_PHONE_CHANGE", "DAYS_REGISTRATION"]

# WoE / IV settings
MAX_BINS = 8
MIN_BIN_SHARE = 0.05
RARE_CATEGORY_SHARE = 0.01
IV_MIN = 0.02          # below this a feature is too weak
CORR_MAX = 0.70        # drop the weaker of two WoE features above this correlation

# Scorecard scaling: 600 points = odds of 50:1 good:bad, +20 points doubles the odds
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

# Simple profit assumptions for the cut-off, in "units" per loan
PROFIT_GOOD = 1.0      # margin earned on a loan that is repaid
LOSS_BAD = 5.0         # loss on a loan that defaults
