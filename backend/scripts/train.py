"""Train the RiskSage ensemble and score every user-day.

Usage:
    .venv/bin/python scripts/train.py [data_dir] [models_dir] [--fit-until YYYY-MM-DD]

--fit-until fits the models only on days up to that date, then scores
every day. Use it with real data when you have a known-clean window:
fit on the clean weeks, score the rest.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from risksage.features import build_features
from risksage.models import Ensemble


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("models_dir", nargs="?", default="models")
    ap.add_argument("--fit-until", default=None,
                    help="fit only on days up to YYYY-MM-DD, score all days")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    feats_path = data_dir / "features.csv"
    if feats_path.exists():
        feats = pd.read_csv(feats_path)
    else:
        feats = build_features(data_dir)
        feats.to_csv(feats_path, index=False)

    fit_feats = feats
    if args.fit_until:
        until = date.fromisoformat(args.fit_until)
        fit_feats = feats[pd.to_datetime(feats["day"]).dt.date <= until]
        print(f"fitting on {len(fit_feats)} rows up to {until}, "
              f"scoring all {len(feats)}")

    ens = Ensemble(models_dir)
    info = ens.fit(fit_feats)
    scored = ens.score(feats)
    scored.to_csv(data_dir / "scored.csv", index=False)

    flagged = scored[scored["risk_score"] >= 60]
    tp = int(((flagged["label"] == 1)).sum())
    print(json.dumps({
        "torch": info["torch"], "benign_days": info["benign_days"],
        "p99": info["p99"], "rows_scored": len(scored),
        "flagged_ge_60": len(flagged),
        "true_positives": tp,
        "malicious_days_total": int(scored["label"].sum()),
    }, indent=2))
    top = scored.sort_values("risk_score", ascending=False).head(10)
    print(top[["user", "day", "scenario", "risk_score", "threat_level",
               "score_if", "score_ae", "score_lstm"]].to_string(index=False))


if __name__ == "__main__":
    main()
