"""Day 1 - clean the raw file, engineer features and make a train/test split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (CATEGORICAL_RAW, DROP_AFTER_FE, ENGINEERED, ID_COL,
                    NUMERIC_RAW, PROTECTED, RANDOM_STATE, RAW_FILE, REPORTS_DIR,
                    TARGET, TEST_FILE, TEST_SIZE, TRAIN_FILE)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 365243 in DAYS_EMPLOYED is a placeholder (mostly pensioners / unemployed)
    df["EMPLOYED_ANOMALY"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan

    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25
    df["YEARS_ID_PUBLISH"] = -df["DAYS_ID_PUBLISH"] / 365.25
    df["YEARS_LAST_PHONE_CHANGE"] = -df["DAYS_LAST_PHONE_CHANGE"] / 365.25

    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    # Annuity is a yearly payment in this dataset, so term in months = credit / annuity * 12
    df["CREDIT_TERM_MONTHS"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"] * 12
    df["GOODS_CREDIT_RATIO"] = df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"]
    df["EXT_SOURCE_MEAN"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan)
    return df.drop(columns=DROP_AFTER_FE)


def main() -> None:
    cols = [ID_COL, TARGET] + NUMERIC_RAW + CATEGORICAL_RAW + PROTECTED
    df = pd.read_csv(RAW_FILE, usecols=cols)
    print(f"Loaded {len(df):,} applications, default rate {df[TARGET].mean():.2%}")

    # Tidy categorical values
    for c in CATEGORICAL_RAW + PROTECTED:
        df[c] = df[c].fillna("MISSING").astype(str)
    df.loc[df["ORGANIZATION_TYPE"] == "XNA", "ORGANIZATION_TYPE"] = "MISSING"
    df = df[df["CODE_GENDER"] != "XNA"]          # 4 rows with unknown gender

    df = engineer(df)

    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET],
                                   random_state=RANDOM_STATE)
    train.to_parquet(TRAIN_FILE, index=False)
    test.to_parquet(TEST_FILE, index=False)

    summary = pd.DataFrame({
        "split": ["train", "test"],
        "rows": [len(train), len(test)],
        "default_rate": [train[TARGET].mean(), test[TARGET].mean()],
    })
    summary.to_csv(REPORTS_DIR / "split_summary.csv", index=False)
    print(summary.to_string(index=False))

    features = [c for c in NUMERIC_RAW + ENGINEERED + CATEGORICAL_RAW if c in df.columns]
    missing = df[features].isna().mean().sort_values(ascending=False).rename("missing_share")
    missing.to_csv(REPORTS_DIR / "missing_values.csv")
    print(f"Saved train/test to {TRAIN_FILE.parent}")


if __name__ == "__main__":
    main()
