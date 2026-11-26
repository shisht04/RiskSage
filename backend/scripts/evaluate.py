"""Evaluate the RiskSage ensemble against ground-truth labels.

Usage:
    .venv/bin/python scripts/evaluate.py [data_dir]

The 2026-11-27 row for CERT-AT6539 is excluded: it came from a manual
ingest test during development, not from the generated corpus, so it
has no ground-truth label.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def main() -> None:
    data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    s = pd.read_csv(data_dir / "scored.csv")
    s = s[~((s["user"] == "CERT-AT6539") & (s["day"] == "2026-11-27"))]
    y = s["label"].astype(int)
    print(f"rows={len(s)} malicious={int(y.sum())} benign={int((y == 0).sum())}")
    print(f"ROC-AUC (risk_score): {roc_auc_score(y, s['risk_score']):.3f}")
    print()
    print(f"{'thr':>4} {'prec':>6} {'rec':>6} {'F1':>6} {'TP':>4} {'FP':>4}")
    for thr in (40, 60, 80, 90):
        pred = (s["risk_score"] >= thr).astype(int)
        print(f"{thr:>4} {precision_score(y, pred, zero_division=0):6.3f} "
              f"{recall_score(y, pred, zero_division=0):6.3f} "
              f"{f1_score(y, pred, zero_division=0):6.3f} "
              f"{int(((pred == 1) & (y == 1)).sum()):>4} "
              f"{int(((pred == 1) & (y == 0)).sum()):>4}")
    print()
    print("Threat bands (benign / malicious):")
    for band, lo, hi in (("Critical", 80, 101), ("High", 60, 80),
                         ("Medium", 40, 60), ("Low", 0, 40)):
        b = s[(s["risk_score"] >= lo) & (s["risk_score"] < hi)]
        print(f"  {band:>8}: benign={int((b['label'] == 0).sum()):>4} "
              f"malicious={int((b['label'] == 1).sum()):>3}")
    print()
    print("Recall per scenario at risk >= 60:")
    for scen, g in s[s["label"] == 1].groupby("scenario"):
        flagged = (g["risk_score"] >= 60).sum()
        print(f"  {scen:>16}: {flagged}/{len(g)} "
              f"(worst day {g['risk_score'].max():.1f})")
    print()
    print("False positives at risk >= 60 (benign days flagged):")
    fp = s[(s["label"] == 0) & (s["risk_score"] >= 60)].sort_values(
        "risk_score", ascending=False)
    print(fp[["user", "day", "risk_score", "file_volume_mb",
              "external_emails", "after_hours_logins"]].head(10)
          .to_string(index=False) if len(fp) else "  none")
    print()
    print("Missed malicious days (risk < 60):")
    miss = s[(s["label"] == 1) & (s["risk_score"] < 60)]
    print(miss[["user", "day", "scenario", "risk_score"]].to_string(index=False)
          if len(miss) else "  none")


if __name__ == "__main__":
    main()
