"""Day 2 - EDA, WoE binning and Information Value (IV) feature selection."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import woe
from config import (CATEGORICAL_RAW, CORR_MAX, ENGINEERED, FIG_DIR, IV_MIN,
                    MAX_BINS, MIN_BIN_SHARE, MODELS_DIR, NUMERIC_RAW,
                    RARE_CATEGORY_SHARE, REPORTS_DIR, TARGET, TRAIN_FILE)


def strength(iv: float) -> str:
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    return "strong"


def plot_eda(train: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    train[TARGET].value_counts().sort_index().plot.bar(ax=axes[0], color=["#4C78A8", "#E45756"])
    axes[0].set_title("Target balance (1 = default)")
    axes[0].set_xticklabels(["Repaid", "Default"], rotation=0)

    age = pd.cut(train["AGE_YEARS"], [20, 30, 40, 50, 60, 70])
    train.groupby(age, observed=True)[TARGET].mean().plot.bar(ax=axes[1], color="#4C78A8")
    axes[1].set_title("Default rate by age band")
    axes[1].set_ylabel("Default rate")

    ext = pd.qcut(train["EXT_SOURCE_MEAN"], 10, duplicates="drop")
    train.groupby(ext, observed=True)[TARGET].mean().plot(ax=axes[2], marker="o", color="#E45756")
    axes[2].set_title("Default rate by external score decile")
    axes[2].set_xticks([])
    axes[2].set_xlabel("Low score  ->  high score")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_eda_overview.png", dpi=120)
    plt.close(fig)


def plot_iv(iv: pd.DataFrame) -> None:
    top = iv.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#4C78A8" if s else "#BBBBBB" for s in top["selected"]]
    ax.barh(top["feature"], top["iv"], color=colors)
    ax.axvline(IV_MIN, color="grey", ls="--", lw=1)
    ax.set_title("Information Value (blue = kept in scorecard)")
    ax.set_xlabel("IV")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_information_value.png", dpi=120)
    plt.close(fig)


def plot_woe(specs: dict, features: list) -> None:
    n = len(features[:6])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, feat in zip(axes.flat, features[:6]):
        tab = specs[feat]["table"]
        ax.bar(tab["bin"].astype(str), tab["woe"], color="#4C78A8")
        ax.set_title(feat)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.axhline(0, color="black", lw=0.8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("WoE by bin, top features (higher = safer)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_woe_top_features.png", dpi=120)
    plt.close(fig)


def main() -> None:
    train = pd.read_parquet(TRAIN_FILE)
    y = train[TARGET]
    plot_eda(train)

    numeric = [c for c in NUMERIC_RAW + ENGINEERED if c in train.columns]
    categorical = [c for c in CATEGORICAL_RAW if c in train.columns]

    specs = {}
    for c in numeric:
        specs[c] = woe.fit_numeric(train[c], y, MAX_BINS, MIN_BIN_SHARE)
    for c in categorical:
        specs[c] = woe.fit_categorical(train[c], y, RARE_CATEGORY_SHARE)

    iv = pd.DataFrame({"feature": list(specs), "iv": [s["iv"] for s in specs.values()]})
    iv = iv.sort_values("iv", ascending=False).reset_index(drop=True)
    iv["strength"] = iv["iv"].map(strength)

    # Step 1: keep features with IV >= IV_MIN
    candidates = iv.loc[iv["iv"] >= IV_MIN, "feature"].tolist()
    # Step 2: drop the weaker of any highly correlated pair (on WoE values)
    woe_train = woe.transform(train, {f: specs[f] for f in candidates})
    corr = woe_train.corr().abs()
    kept = []
    for f in candidates:                      # candidates are already sorted by IV
        if all(corr.loc[f, k] < CORR_MAX for k in kept):
            kept.append(f)
    iv["selected"] = iv["feature"].isin(kept)
    iv["reason"] = "kept"
    iv.loc[iv["iv"] < IV_MIN, "reason"] = "IV too low"
    iv.loc[(iv["iv"] >= IV_MIN) & ~iv["selected"], "reason"] = "correlated with a stronger feature"
    iv.to_csv(REPORTS_DIR / "information_value.csv", index=False)

    # Bin tables for every kept feature
    rows = []
    for f in kept:
        t = specs[f]["table"].copy()
        t.insert(0, "feature", f)
        rows.append(t)
    pd.concat(rows).to_csv(REPORTS_DIR / "woe_bins.csv", index=False)

    plot_iv(iv)
    plot_woe(specs, kept)

    serialisable = {f: {k: v for k, v in specs[f].items() if k != "table"} for f in kept}
    with open(MODELS_DIR / "woe_bins.json", "w") as fh:
        json.dump(serialisable, fh, indent=2)

    print(iv.head(25).to_string(index=False))
    print(f"\nKept {len(kept)} features: {kept}")


if __name__ == "__main__":
    main()
