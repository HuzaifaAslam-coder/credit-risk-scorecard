"""Fill the results tables in README.md and model_card.md from the saved reports.

Text between <!-- RESULTS_START --> and <!-- RESULTS_END --> is replaced each time you run this.
"""
import json
import re

import pandas as pd

from config import REPORTS_DIR, ROOT

FRIENDLY = {
    "NAME_FAMILY_STATUS": "Family status",
    "EXT_SOURCE_1": "External credit score 1", "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3", "EXT_SOURCE_MEAN": "Average external credit score",
    "AGE_YEARS": "Age", "YEARS_EMPLOYED": "Years in current job",
    "CREDIT_INCOME_RATIO": "Loan amount / income", "ANNUITY_INCOME_RATIO": "Repayment / income",
    "CREDIT_TERM_MONTHS": "Loan term", "GOODS_CREDIT_RATIO": "Goods price / loan amount",
    "NAME_EDUCATION_TYPE": "Education", "NAME_INCOME_TYPE": "Income type",
    "ORGANIZATION_TYPE": "Employer type", "OCCUPATION_TYPE": "Occupation",
    "YEARS_ID_PUBLISH": "Years since ID issued", "YEARS_LAST_PHONE_CHANGE": "Years since phone change",
    "REGION_RATING_CLIENT": "Region rating", "FLAG_DOCUMENT_3": "Provided document 3",
    "EMPLOYED_ANOMALY": "No employment record", "NAME_CONTRACT_TYPE": "Loan type",
    "FLAG_OWN_CAR": "Owns a car", "AMT_GOODS_PRICE": "Goods price", "OWN_CAR_AGE": "Car age",
}


def block() -> str:
    m = json.loads((REPORTS_DIR / "metrics.json").read_text())
    d = json.loads((REPORTS_DIR / "decision_summary.json").read_text())
    iv = pd.read_csv(REPORTS_DIR / "information_value.csv")
    bands = pd.read_csv(REPORTS_DIR / "score_bands.csv")
    card = json.loads((ROOT / "models" / "scorecard.json").read_text())

    lines = ["| Model | Gini | KS | AUC | Brier |", "|---|---|---|---|---|"]
    for key, label in [("scorecard", f"Logistic scorecard ({m['scorecard_features']} features)"),
                       ("lightgbm", "LightGBM (challenger)")]:
        r = m[key]
        lines.append(f"| {label} | {r['gini']:.3f} | {r['ks']:.3f} | {r['auc']:.3f} | {r['brier']:.4f} |")

    lines += ["", f"**Cut-off:** approve if score is **{d['cutoff']}** or higher. "
                  f"That approves **{d['approval_rate']:.0%}** of applicants and cuts the default rate among "
                  f"approved loans from {d['test_default_rate']:.1%} to **{d['bad_rate_approved']:.1%}**. "
                  f"Profit per applicant rises from {d['profit_per_applicant_approve_all']:.3f} "
                  f"(approve everyone) to {d['profit_per_applicant']:.3f} units.",
              "", f"**Stability:** PSI between train and test scores = **{d['psi_train_vs_test']:.3f}** "
                  f"({'stable' if d['psi_train_vs_test'] < 0.1 else 'needs a look'}).",
              "", f"**Fairness:** lowest approval-rate ratio between groups is "
                  f"{d['min_approval_ratio_gender']:.2f} for gender and {d['min_approval_ratio_age']:.2f} for age band "
                  f"(1.00 = equal; below 0.80 is a common warning sign).", "",
              "| Risk band | Applicants | Default rate | Score range |", "|---|---|---|---|"]
    for _, b in bands.iterrows():
        lines.append(f"| {b['band']} | {int(b['applicants']):,} | {b['default_rate']:.1%} | "
                     f"{int(b['min_score'])} to {int(b['max_score'])} |")

    lines += ["", "**Features in the scorecard (by Information Value):**", ""]
    kept = iv[iv["selected"] & iv["feature"].isin(card["features"])]
    for _, r in kept.iterrows():
        lines.append(f"- {FRIENDLY.get(r['feature'], r['feature'])} (IV {r['iv']:.3f}, {r['strength']})")
    return "\n".join(lines)


def fill(path, text: str) -> None:
    content = path.read_text(encoding="utf-8")
    new = re.sub(r"<!-- RESULTS_START -->.*?<!-- RESULTS_END -->",
                 f"<!-- RESULTS_START -->\n{text}\n<!-- RESULTS_END -->", content, flags=re.S)
    path.write_text(new, encoding="utf-8")
    print(f"Updated {path.name}")


if __name__ == "__main__":
    text = block()
    fill(ROOT / "README.md", text)
    fill(ROOT / "model_card.md", text)
