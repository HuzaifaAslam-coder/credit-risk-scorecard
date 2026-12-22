"""Day 4 - profit-based cut-off, score bands, PSI stability check and fairness check."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR, LOSS_BAD, MODELS_DIR, PROFIT_GOOD, REPORTS_DIR, TARGET


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> tuple[float, pd.DataFrame]:
    """Population Stability Index. <0.1 stable, 0.1-0.25 watch, >0.25 shifted."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = pd.Series(pd.cut(expected, edges)).value_counts(normalize=True, sort=False)
    a = pd.Series(pd.cut(actual, edges)).value_counts(normalize=True, sort=False)
    e, a = e.clip(lower=1e-6), a.clip(lower=1e-6)
    parts = (a - e) * np.log(a / e)
    table = pd.DataFrame({"expected_share": e.values, "actual_share": a.values, "psi_part": parts.values},
                         index=[str(i) for i in e.index])
    return float(parts.sum()), table


def main() -> None:
    test = pd.read_parquet(REPORTS_DIR / "test_scores.parquet")
    train_scores = pd.read_parquet(REPORTS_DIR / "train_scores.parquet")["score"].values

    # ---------- 1. Profit-based cut-off ----------
    cutoffs = np.arange(int(test["score"].quantile(0.01)), int(test["score"].quantile(0.99)) + 1)
    rows = []
    for c in cutoffs:
        approved = test["score"] >= c
        goods = ((test[TARGET] == 0) & approved).sum()
        bads = ((test[TARGET] == 1) & approved).sum()
        rows.append({"cutoff": int(c), "approval_rate": approved.mean(),
                     "bad_rate_approved": bads / max(approved.sum(), 1),
                     "profit_per_applicant": (goods * PROFIT_GOOD - bads * LOSS_BAD) / len(test)})
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["profit_per_applicant"].idxmax()]
    approve_all = ((test[TARGET] == 0).sum() * PROFIT_GOOD - (test[TARGET] == 1).sum() * LOSS_BAD) / len(test)
    curve.to_csv(REPORTS_DIR / "cutoff_curve.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(curve["cutoff"], curve["profit_per_applicant"], color="#4C78A8", label="Profit per applicant")
    ax1.axvline(best["cutoff"], color="black", ls="--", lw=1)
    ax1.set(xlabel="Score cut-off (approve if score >= cut-off)", ylabel="Profit per applicant (units)")
    ax2 = ax1.twinx()
    ax2.plot(curve["cutoff"], curve["approval_rate"], color="#E45756", label="Approval rate")
    ax2.set_ylabel("Approval rate")
    ax1.set_title(f"Best cut-off = {int(best['cutoff'])} "
                  f"(approve {best['approval_rate']:.0%}, bad rate {best['bad_rate_approved']:.1%})")
    fig.legend(loc="lower left", bbox_to_anchor=(0.1, 0.12))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_profit_cutoff.png", dpi=120)
    plt.close(fig)

    # ---------- 2. Score bands ----------
    q = np.quantile(train_scores, [0.2, 0.4, 0.6, 0.8])
    band_edges = [-np.inf] + [int(round(v)) for v in q] + [np.inf]
    band_labels = ["E (highest risk)", "D", "C", "B", "A (lowest risk)"]
    test["band"] = pd.cut(test["score"], band_edges, labels=band_labels, right=False)
    bands = test.groupby("band", observed=True).agg(
        applicants=(TARGET, "size"), default_rate=(TARGET, "mean"),
        min_score=("score", "min"), max_score=("score", "max")).reset_index()
    bands.to_csv(REPORTS_DIR / "score_bands.csv", index=False)

    # ---------- 3. Stability (PSI train vs test) ----------
    psi_value, psi_table = psi(train_scores, test["score"].values)
    psi_table.to_csv(REPORTS_DIR / "psi_table.csv")

    # ---------- 4. Fairness check at the chosen cut-off ----------
    test["approved"] = test["score"] >= best["cutoff"]
    test["age_band"] = pd.cut(test["AGE_YEARS"], [0, 30, 45, 60, 120],
                              labels=["<30", "30-44", "45-59", "60+"])
    fair_rows = []
    for col in ["CODE_GENDER", "age_band"]:
        for grp, g in test.groupby(col, observed=True):
            goods = g[g[TARGET] == 0]
            fair_rows.append({"attribute": col, "group": str(grp), "applicants": len(g),
                              "actual_default_rate": g[TARGET].mean(),
                              "approval_rate": g["approved"].mean(),
                              "good_payer_approval_rate": goods["approved"].mean(),
                              "bad_rate_if_approved": g.loc[g["approved"], TARGET].mean()})
    fair = pd.DataFrame(fair_rows)
    for col in ["CODE_GENDER", "age_band"]:
        m = fair["attribute"] == col
        top = fair.loc[m, "approval_rate"].max()
        fair.loc[m, "approval_ratio_vs_best"] = fair.loc[m, "approval_rate"] / top
    fair.to_csv(REPORTS_DIR / "fairness.csv", index=False)

    summary = {
        "cutoff": int(best["cutoff"]),
        "approval_rate": round(float(best["approval_rate"]), 4),
        "bad_rate_approved": round(float(best["bad_rate_approved"]), 4),
        "profit_per_applicant": round(float(best["profit_per_applicant"]), 4),
        "profit_per_applicant_approve_all": round(float(approve_all), 4),
        "test_default_rate": round(float(test[TARGET].mean()), 4),
        "psi_train_vs_test": round(psi_value, 4),
        "band_edges": band_edges[1:-1],
        "min_approval_ratio_gender": round(float(fair.loc[fair.attribute == "CODE_GENDER", "approval_ratio_vs_best"].min()), 3),
        "min_approval_ratio_age": round(float(fair.loc[fair.attribute == "age_band", "approval_ratio_vs_best"].min()), 3),
    }
    with open(REPORTS_DIR / "decision_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # The app needs the cut-off and bands too
    card_path = MODELS_DIR / "scorecard.json"
    card = json.loads(card_path.read_text())
    card["cutoff"] = summary["cutoff"]
    card["band_edges"] = summary["band_edges"]
    card["band_labels"] = band_labels
    card_path.write_text(json.dumps(card, indent=2))

    print(json.dumps(summary, indent=2))
    print(bands.to_string(index=False))
    print(fair.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
