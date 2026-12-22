"""Weight of Evidence (WoE) binning helpers.

WoE of a bin = ln( share of all goods in the bin / share of all bads in the bin ).
Positive WoE = safer than average, negative WoE = riskier than average.
Information Value (IV) = sum over bins of (good share - bad share) * WoE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SMOOTH = 0.5  # avoids log(0) when a bin has no goods or no bads


def _woe_table(bins: pd.Series, y: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame({"bin": bins.values, "y": y.values})
    g = t.groupby("bin", observed=True)["y"].agg(count="size", bad="sum")
    g["good"] = g["count"] - g["bad"]
    total_good, total_bad = g["good"].sum(), g["bad"].sum()
    g["good_share"] = (g["good"] + SMOOTH) / (total_good + SMOOTH * len(g))
    g["bad_share"] = (g["bad"] + SMOOTH) / (total_bad + SMOOTH * len(g))
    g["woe"] = np.log(g["good_share"] / g["bad_share"])
    g["iv_part"] = (g["good_share"] - g["bad_share"]) * g["woe"]
    g["bad_rate"] = g["bad"] / g["count"]
    g["pop_share"] = g["count"] / g["count"].sum()
    return g


def _is_monotonic(values) -> bool:
    d = np.diff(values)
    return bool(np.all(d >= 0) or np.all(d <= 0))


def fit_numeric(x: pd.Series, y: pd.Series, max_bins: int, min_share: float) -> dict:
    """Quantile bins, reduced until bad rate is monotonic across bins."""
    present = x.notna()
    xs, ys = x[present], y[present]
    edges = None
    for n in range(max_bins, 1, -1):
        try:
            _, cand = pd.qcut(xs, q=n, retbins=True, duplicates="drop")
        except ValueError:
            continue
        cand = np.unique(cand)
        if len(cand) < 3:
            continue
        cand[0], cand[-1] = -np.inf, np.inf
        b = pd.cut(xs, cand, include_lowest=True)
        tab = _woe_table(b, ys)
        if tab["pop_share"].min() * present.mean() < min_share * 0.5:
            continue
        if _is_monotonic(tab["bad_rate"].values):
            edges = cand
            break
    if edges is None:  # fall back to a single split at the median
        edges = np.array([-np.inf, float(xs.median()), np.inf])

    labels = [f"[{_fmt(edges[i])}, {_fmt(edges[i + 1])})" for i in range(len(edges) - 1)]
    binned = pd.cut(x, edges, labels=labels, right=False).astype(object)
    binned = binned.where(x.notna(), "MISSING")
    tab = _woe_table(binned, y)
    tab = tab.reindex([l for l in labels + ["MISSING"] if l in tab.index])  # keep numeric order

    woe ={lab: float(tab.loc[lab, "woe"]) if lab in tab.index else 0.0 for lab in labels}
    missing_woe = float(tab.loc["MISSING", "woe"]) if "MISSING" in tab.index else 0.0
    return {
        "type": "numeric",
        "edges": [float(e) for e in edges],
        "labels": labels,
        "woe": woe,
        "missing_woe": missing_woe,
        "iv": float(tab["iv_part"].sum()),
        "table": tab.reset_index(),
    }


def fit_categorical(x: pd.Series, y: pd.Series, rare_share: float) -> dict:
    x = x.fillna("MISSING").astype(str)
    shares = x.value_counts(normalize=True)
    rare = set(shares[shares < rare_share].index) - {"MISSING"}
    grouped = x.where(~x.isin(rare), "OTHER")
    tab = _woe_table(grouped, y)
    woe = {str(k): float(v) for k, v in tab["woe"].items()}
    return {
        "type": "categorical",
        "woe": woe,
        "rare": sorted(rare),
        "other_woe": woe.get("OTHER", 0.0),
        "iv": float(tab["iv_part"].sum()),
        "table": tab.reset_index(),
    }


def numeric_label(value, spec: dict) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "MISSING"
    edges = spec["edges"]
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return spec["labels"][i]
    return spec["labels"][-1]


def categorical_label(value, spec: dict) -> str:
    v = "MISSING" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    if v in spec["woe"]:
        return v
    return "OTHER" if "OTHER" in spec["woe"] else v


def transform(df: pd.DataFrame, specs: dict) -> pd.DataFrame:
    """Replace each feature with its WoE value."""
    out = pd.DataFrame(index=df.index)
    for feat, spec in specs.items():
        if spec["type"] == "numeric":
            labels = pd.cut(df[feat], spec["edges"], labels=spec["labels"], right=False).astype(object)
            out[feat] = labels.map(spec["woe"]).fillna(spec["missing_woe"])
        else:
            labels = df[feat].map(lambda v: categorical_label(v, spec))
            out[feat] = labels.map(lambda l: spec["woe"].get(l, spec["other_woe"]))
    return out.astype(float)


def _fmt(v: float) -> str:
    if np.isinf(v):
        return "-inf" if v < 0 else "inf"
    return f"{v:.4g}"
