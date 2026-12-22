"""Explainable credit risk scorecard - Streamlit app.

Run locally:  streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CARD = json.loads((ROOT / "models" / "scorecard.json").read_text())
FIG = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"

FRIENDLY = {
    "EXT_SOURCE_1": "External credit score 1", "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3", "EXT_SOURCE_MEAN": "Average external credit score",
    "AGE_YEARS": "Age (years)", "YEARS_EMPLOYED": "Years in current job",
    "EMPLOYED_ANOMALY": "No employment record (1 = yes)",
    "CREDIT_INCOME_RATIO": "Loan amount / yearly income", "ANNUITY_INCOME_RATIO": "Yearly repayment / income",
    "CREDIT_TERM_MONTHS": "Loan term (months)", "GOODS_CREDIT_RATIO": "Goods price / loan amount",
    "YEARS_ID_PUBLISH": "Years since ID document issued", "YEARS_LAST_PHONE_CHANGE": "Years since phone change",
    "AMT_INCOME_TOTAL": "Yearly income", "AMT_CREDIT": "Loan amount", "AMT_ANNUITY": "Yearly repayment",
    "AMT_GOODS_PRICE": "Goods price", "CNT_CHILDREN": "Number of children", "CNT_FAM_MEMBERS": "Family size",
    "OWN_CAR_AGE": "Car age (years)", "REGION_RATING_CLIENT": "Region rating (1 best - 3 worst)",
    "REGION_POPULATION_RELATIVE": "Region population density",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Credit bureau enquiries in last year",
    "DEF_30_CNT_SOCIAL_CIRCLE": "Defaults in social circle (30 days)", "FLAG_DOCUMENT_3": "Provided document 3",
    "NAME_CONTRACT_TYPE": "Loan type", "FLAG_OWN_CAR": "Owns a car", "FLAG_OWN_REALTY": "Owns property",
    "NAME_INCOME_TYPE": "Income type", "NAME_EDUCATION_TYPE": "Education", "NAME_FAMILY_STATUS": "Family status",
    "NAME_HOUSING_TYPE": "Housing", "OCCUPATION_TYPE": "Occupation", "ORGANIZATION_TYPE": "Employer type",
}


def show(v) -> str:
    if v is None:
        return "not available"
    return f"{v:,.2f}" if isinstance(v, float) else str(v)


def name(f: str) -> str:
    return FRIENDLY.get(f, f)


def bin_for(value, e: dict) -> str:
    if e["type"] == "numeric":
        if value is None:
            return "MISSING"
        edges = e["edges"]
        for i in range(len(edges) - 1):
            if edges[i] <= value < edges[i + 1]:
                return e["labels"][i]
        return e["labels"][-1]
    return value if value in e["points"] else "OTHER"


def points_for(value, e: dict) -> int:
    b = bin_for(value, e)
    if e["type"] == "numeric":
        return e["points"][b]
    return e["points"].get(b, e["other_points"])


def score_to_pd(score: float) -> float:
    return float(1 / (1 + np.exp((score - CARD["offset"]) / CARD["factor"])))


def band_for(score: float) -> str:
    edges = CARD.get("band_edges", [])
    labels = CARD.get("band_labels", [])
    for edge, label in zip(edges, labels):
        if score < edge:
            return label
    return labels[-1] if labels else "-"


st.set_page_config(page_title="Credit risk scorecard", page_icon="💳", layout="wide")
st.title("Explainable credit risk scorecard")
st.caption("Points-based scorecard trained on the Home Credit Default Risk data. "
           "Portfolio project - not for real lending decisions.")

tab_score, tab_perf, tab_card, tab_about = st.tabs(
    ["Score an applicant", "Model performance", "Points table", "About"])

with tab_score:
    left, right = st.columns([1, 1.2])
    inputs = {}
    with left:
        st.subheader("Applicant details")
        for f, e in CARD["features"].items():
            ui = e["ui"]
            if e["type"] == "numeric":
                missing = False
                if ui["can_be_missing"]:
                    missing = st.checkbox(f"{name(f)}: not available", key=f"miss_{f}")
                if missing:
                    inputs[f] = None
                else:
                    lo, hi, med = ui["low"], ui["high"], ui["median"]
                    step = (hi - lo) / 100 if hi > lo else 1.0
                    inputs[f] = st.slider(name(f), float(lo), float(hi), float(med), step=float(step), key=f)
            else:
                opts = ui["options"]
                inputs[f] = st.selectbox(name(f), opts, index=opts.index(ui["default"]), key=f)

    rows = []
    for f, e in CARD["features"].items():
        pts = points_for(inputs[f], e)
        best = max(e["points"].values()) if e["type"] == "numeric" else max(
            list(e["points"].values()) + [e["other_points"]])
        rows.append({"Feature": name(f), "Value": show(inputs[f]),
                     "Bin": bin_for(inputs[f], e), "Points": pts, "Points lost vs best": best - pts})
    breakdown = pd.DataFrame(rows)
    score = int(breakdown["Points"].sum())
    pd_est = score_to_pd(score)
    cutoff = CARD.get("cutoff")
    decision = "Approve" if cutoff is None or score >= cutoff else "Refer / decline"

    with right:
        st.subheader("Result")
        c1, c2, c3 = st.columns(3)
        c1.metric("Score", score, help=f"{CARD['base_score']} points = odds of {CARD['base_odds']}:1. "
                                       f"Every +{CARD['pdo']} points doubles the odds of repaying.")
        c2.metric("Chance of default", f"{pd_est:.1%}")
        c3.metric("Risk band", band_for(score))
        if decision == "Approve":
            st.success(f"**{decision}** - score is at or above the cut-off of {cutoff}.")
        else:
            st.error(f"**{decision}** - score is below the cut-off of {cutoff}.")

        st.markdown("**Top reasons holding the score down**")
        reasons = breakdown[breakdown["Points lost vs best"] > 0].nlargest(3, "Points lost vs best")
        if reasons.empty:
            st.write("This applicant gets the best points on every feature.")
        for _, r in reasons.iterrows():
            st.write(f"- **{r['Feature']}** ({r['Value']}): {int(r['Points lost vs best'])} points below the best band")

        st.markdown("**Full points breakdown**")
        st.dataframe(breakdown, hide_index=True)

with tab_perf:
    metrics_path = REPORTS / "metrics.json"
    decision_path = REPORTS / "decision_summary.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        st.subheader("Test set results")
        st.dataframe(pd.DataFrame(
            {"Model": ["Logistic scorecard", "LightGBM"],
             "Gini": [m["scorecard"]["gini"], m["lightgbm"]["gini"]],
             "KS": [m["scorecard"]["ks"], m["lightgbm"]["ks"]],
             "AUC": [m["scorecard"]["auc"], m["lightgbm"]["auc"]],
             "Brier": [m["scorecard"]["brier"], m["lightgbm"]["brier"]]}), hide_index=True)
    if decision_path.exists():
        d = json.loads(decision_path.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cut-off", d["cutoff"])
        c2.metric("Approval rate", f"{d['approval_rate']:.0%}")
        c3.metric("Default rate if approved", f"{d['bad_rate_approved']:.1%}",
                  delta=f"{d['bad_rate_approved'] - d['test_default_rate']:+.1%} vs approve all",
                  delta_color="inverse")
        c4.metric("PSI (train vs test)", d["psi_train_vs_test"], help="Below 0.1 = stable")
    for img, cap in [("04_roc_calibration.png", "ROC and calibration"),
                     ("05_profit_cutoff.png", "Choosing the cut-off"),
                     ("02_information_value.png", "Feature strength (IV)"),
                     ("06_lightgbm_shap.png", "LightGBM feature importance (SHAP)")]:
        if (FIG / img).exists():
            st.image(str(FIG / img), caption=cap)
    if (REPORTS / "fairness.csv").exists():
        st.subheader("Fairness check at the cut-off")
        st.caption("Gender is not a model input. It is only used here to check outcomes.")
        st.dataframe(pd.read_csv(REPORTS / "fairness.csv").round(3), hide_index=True)

with tab_card:
    st.subheader("Scorecard points table")
    st.caption("An applicant's score is the sum of the points for the bin they fall into on each feature.")
    for f, e in CARD["features"].items():
        with st.expander(name(f)):
            tbl = pd.DataFrame({"Bin": list(e["points"]), "Points": list(e["points"].values())})
            st.dataframe(tbl, hide_index=True)

with tab_about:
    readme_bits = """
**What this is.** A credit scorecard of the kind UK lenders use, built from Weight of Evidence (WoE)
binning and logistic regression, then turned into points. A LightGBM model is trained as a challenger.

**How to read the score.** 600 points means odds of 50 good payers to 1 defaulter. Every 20 extra points
doubles those odds.

**Why reason codes matter.** Lenders must be able to explain a decision to the customer. Each reason is the
feature where this applicant lost the most points compared with the best band.

**Limits.** Trained on historical data from one lender in another country. Not tested for real lending,
and not a substitute for affordability checks.
"""
    st.markdown(readme_bits)
    st.markdown("Source code: [GitHub](https://github.com/HuzaifaAslam-coder/credit-risk-scorecard)")
