"""Day 3 - points-based logistic scorecard vs LightGBM, with Gini, KS and calibration."""
import json
import warnings

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

import woe
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")

from config import (BASE_ODDS, BASE_SCORE, CATEGORICAL_RAW, FIG_DIR, ID_COL,
                    MODELS_DIR, PDO, RANDOM_STATE, REPORTS_DIR, TARGET,
                    TEST_FILE, TRAIN_FILE)


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4),
            "ks": round(ks_stat(y, p), 4), "brier": round(brier_score_loss(y, p), 4)}


def fit_scorecard(X: pd.DataFrame, y: pd.Series):
    """Logistic regression on WoE; drop any feature whose sign is wrong.

    WoE is high for safe bins, so every coefficient (predicting default) must be negative.
    """
    feats = list(X.columns)
    while True:
        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(X[feats], y)
        coefs = pd.Series(lr.coef_[0], index=feats)
        wrong = coefs[coefs >= 0]
        if wrong.empty:
            return lr, feats
        feats.remove(wrong.idxmax())


def build_points(lr, feats, specs) -> dict:
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    n = len(feats)
    b0 = lr.intercept_[0]
    base_per_feat = (offset - factor * b0) / n
    card = {"factor": factor, "offset": offset, "intercept": float(b0),
            "base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO, "features": {}}
    for f, b in zip(feats, lr.coef_[0]):
        spec = specs[f]
        to_pts = lambda w: int(round(base_per_feat - factor * b * w))
        entry = {"type": spec["type"], "coef": float(b)}
        if spec["type"] == "numeric":
            entry["edges"] = spec["edges"]
            entry["labels"] = spec["labels"]
            entry["points"] = {lab: to_pts(spec["woe"][lab]) for lab in spec["labels"]}
            entry["points"]["MISSING"] = to_pts(spec["missing_woe"])
        else:
            entry["points"] = {cat: to_pts(w) for cat, w in spec["woe"].items()}
            entry["rare"] = spec["rare"]
            entry["other_points"] = to_pts(spec["other_woe"])
        card["features"][f] = entry
    return card


def score_with_card(df: pd.DataFrame, card: dict) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    for f, e in card["features"].items():
        if e["type"] == "numeric":
            labels = pd.cut(df[f], e["edges"], labels=e["labels"], right=False).astype(object)
            total += labels.map(e["points"]).fillna(e["points"]["MISSING"])
        else:
            vals = df[f].fillna("MISSING").astype(str)
            total += vals.map(e["points"]).fillna(e["other_points"])
    return total


def score_to_pd(score, card) -> np.ndarray:
    log_odds_good = (np.asarray(score) - card["offset"]) / card["factor"]
    return 1 / (1 + np.exp(log_odds_good))


def main() -> None:
    train = pd.read_parquet(TRAIN_FILE)
    test = pd.read_parquet(TEST_FILE)
    with open(MODELS_DIR / "woe_bins.json") as fh:
        specs = json.load(fh)
    feats = list(specs)

    # ---------- 1. Logistic scorecard ----------
    Xtr, Xte = woe.transform(train, specs), woe.transform(test, specs)
    lr, card_feats = fit_scorecard(Xtr, train[TARGET])
    card = build_points(lr, card_feats, specs)
    # Input ranges for the Streamlit form
    for f, e in card["features"].items():
        if e["type"] == "numeric":
            s = train[f].dropna()
            e["ui"] = {"median": float(s.median()), "low": float(s.quantile(0.01)),
                       "high": float(s.quantile(0.99)), "can_be_missing": bool(train[f].isna().any())}
        else:
            e["ui"] = {"options": sorted(train[f].dropna().astype(str).unique().tolist()),
                       "default": str(train[f].mode()[0])}
    with open(MODELS_DIR / "scorecard.json", "w") as fh:
        json.dump(card, fh, indent=2)

    test_score = score_with_card(test, card)
    train_score = score_with_card(train, card)
    p_card = score_to_pd(test_score, card)

    # ---------- 2. LightGBM challenger (raw features) ----------
    raw_feats = feats
    cat_feats = [c for c in raw_feats if c in CATEGORICAL_RAW]

    def prep(df):
        X = df[raw_feats].copy()
        for c in cat_feats:
            X[c] = X[c].astype("category")
        return X

    Xg_tr, Xg_te = prep(train), prep(test)
    for c in cat_feats:
        Xg_te[c] = pd.Categorical(Xg_te[c], categories=Xg_tr[c].cat.categories)
    X_fit, X_val, y_fit, y_val = train_test_split(Xg_tr, train[TARGET], test_size=0.2,
                                                  stratify=train[TARGET], random_state=RANDOM_STATE)
    gbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31,
                             min_child_samples=100, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_STATE,
                             verbose=-1)
    gbm.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)])
    p_gbm = gbm.predict_proba(Xg_te)[:, 1]
    gbm.booster_.save_model(str(MODELS_DIR / "lightgbm.txt"))

    # SHAP values straight from LightGBM (pred_contrib) - no extra package needed
    sample = Xg_te.sample(min(5000, len(Xg_te)), random_state=RANDOM_STATE)
    contrib = gbm.booster_.predict(sample, pred_contrib=True)[:, :-1]
    shap_imp = pd.Series(np.abs(contrib).mean(axis=0), index=raw_feats).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    shap_imp.tail(15).plot.barh(ax=ax, color="#E45756")
    ax.set_title("LightGBM: mean |SHAP| (top 15)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_lightgbm_shap.png", dpi=120)
    plt.close(fig)

    # ---------- 3. Compare ----------
    y = test[TARGET].values
    results = {"scorecard": metrics(y, p_card), "lightgbm": metrics(y, p_gbm),
               "scorecard_features": len(card_feats),
               "train_gini_scorecard": round(2 * roc_auc_score(train[TARGET], -train_score) - 1, 4)}
    print(json.dumps(results, indent=2))
    with open(REPORTS_DIR / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, p, col in [("Scorecard", p_card, "#4C78A8"), ("LightGBM", p_gbm, "#E45756")]:
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} (Gini {2 * roc_auc_score(y, p) - 1:.3f})", color=col)
        frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        axes[1].plot(mean_pred, frac, marker="o", label=name, color=col)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    lim = max(p_card.max(), p_gbm.max()) * 0.5
    axes[1].plot([0, lim], [0, lim], "k--", lw=0.8)
    axes[1].set(title="Calibration (test set)", xlabel="Predicted default rate", ylabel="Actual default rate")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_roc_calibration.png", dpi=120)
    plt.close(fig)

    # Points table for the README / model card
    rows = []
    for f, e in card["features"].items():
        for bin_label, pts in e["points"].items():
            rows.append({"feature": f, "bin": bin_label, "points": pts})
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "scorecard_points.csv", index=False)

    # Save test-set scores for the cut-off / stability / fairness step
    out = test[[ID_COL, TARGET, "CODE_GENDER", "AGE_YEARS"]].copy()
    out["score"] = test_score.values
    out["pd_scorecard"] = p_card
    out["pd_lightgbm"] = p_gbm
    out.to_parquet(REPORTS_DIR / "test_scores.parquet", index=False)
    pd.DataFrame({"score": train_score.values}).to_parquet(REPORTS_DIR / "train_scores.parquet", index=False)


if __name__ == "__main__":
    main()
