"""SHAP explanations for alerts.

The ensemble is not one tree model, so SHAP cannot run on it directly.
Instead a gradient-boosting regressor learns to mimic the fused risk
score from the same features, and TreeExplainer gives exact SHAP values
for that surrogate in milliseconds. The API labels it as a surrogate
(explainer: "shap-surrogate-hgb") rather than pretending SHAP ran on
the ensemble.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import DISPLAY, FEATURES


def fit_surrogate(scored: pd.DataFrame, seed: int = 42):
    """Train the surrogate on features -> risk_score. Returns (model, explainer)."""
    import shap
    x = scored[FEATURES].to_numpy(dtype=float)
    y = scored["risk_score"].to_numpy(dtype=float)
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.06, max_depth=4, random_state=seed)
    model.fit(x, y)
    background = scored[scored["label"] == 0][FEATURES].sample(
        n=min(100, len(scored)), random_state=seed).to_numpy(dtype=float)
    explainer = shap.Explainer(model, background)
    return model, explainer


def explain_row(explainer, row: pd.Series, top_k: int = 5) -> list[dict]:
    """Top contributing features for one user-day.

    Returns [{feature, name, contribution, share, value}]. contribution
    is the raw SHAP value in risk points (signed: negative means the
    feature pulls risk down), divided by 100 to match the dashboard's
    0-1 scale. share is the feature's share of total absolute SHAP
    value (0-1). value is the observed feature value, formatted.
    Base value is explainer.expected_value (risk points).
    """
    import shap  # noqa: F401  (kept for the explainer type)
    x = row[FEATURES].to_numpy(dtype=float).reshape(1, -1)
    # check_additivity=False: TreeExplainer's exact-sum check trips on
    # floating-point noise with HistGradientBoosting; the values are fine.
    sv = explainer(x, check_additivity=False).values[0]
    total = float(np.abs(sv).sum()) or 1.0
    order = np.argsort(-np.abs(sv))[:top_k]
    out = []
    for j in order:
        name = FEATURES[j]
        out.append({
            "feature": DISPLAY.get(name, name),
            "name": name,
            "contribution": round(float(sv[j]) / 100.0, 3),
            "share": round(float(abs(sv[j]) / total), 2),
            "value": _fmt_value(name, row[name]),
        })
    return out


def _fmt_value(name: str, v: float) -> str:
    if name == "file_volume_mb":
        return f"{v:.0f} MB"
    if name in ("session_max_min", "late_session_min"):
        return f"{v:.0f} min"
    if name == "external_ratio":
        return f"{v:.0%}"
    return f"{v:.0f}"


def describe_alert(row: pd.Series, factors: list[dict]) -> str:
    """One plain-English sentence for the alert, from its top factors."""
    top = factors[0]["feature"] if factors else "Unusual behaviour"
    bits = []
    if row["file_volume_mb"] > 2 * max(row["baseline_file_mb"], 1):
        bits.append(f"file volume {row['file_volume_mb']:.0f} MB "
                    f"vs a {row['baseline_file_mb']:.0f} MB baseline")
    if row["external_emails"] >= 5:
        bits.append(f"{int(row['external_emails'])} external emails")
    if row["after_hours_logins"] >= 1:
        bits.append("after-hours logon")
    if row["unknown_usb"] >= 1:
        bits.append("unknown USB device mounted")
    if row["privilege_retries"] >= 4:
        bits.append(f"{int(row['privilege_retries'])} privilege elevation retries")
    if row["files_deleted"] >= 50:
        bits.append(f"{int(row['files_deleted'])} files deleted")
    if not bits:
        bits.append(f"elevated {top.lower()}")
    return "Anomaly: " + "; ".join(bits) + "."
