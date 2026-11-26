"""Rescore features.csv with the trained ensemble. No retraining.

Use after changing the scoring code (for example a new score column).
Usage: python scripts/rescore.py [data_dir] [models_dir]
"""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from risksage.models import Ensemble

if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    models_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("models")
    feats = pd.read_csv(data_dir / "features.csv")
    feats["day"] = pd.to_datetime(feats["day"])
    scored = Ensemble(models_dir).load().score(feats)
    scored.to_csv(data_dir / "scored.csv", index=False)
    print(f"scored {len(scored)} rows -> {data_dir / 'scored.csv'}")
