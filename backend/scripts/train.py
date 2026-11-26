"""Train the RiskSage ensemble and score every user-day.

Usage:
    .venv/bin/python scripts/train.py [data_dir] [models_dir]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from risksage.features import build_features
from risksage.models import Ensemble


def main() -> None:
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    models_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "models")
    feats_path = data_dir / "features.csv"
    if feats_path.exists():
        feats = pd.read_csv(feats_path)
    else:
        feats = build_features(data_dir)
        feats.to_csv(feats_path, index=False)

    ens = Ensemble(models_dir)
    info = ens.fit(feats)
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
