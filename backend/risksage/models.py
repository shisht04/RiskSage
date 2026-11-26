"""Ensemble anomaly detection.

Three unsupervised models, each catching something different, fused
into one 0-100 risk score per user-day:

  Isolation Forest  sudden single-day outliers
  Autoencoder       reconstruction error on odd feature combinations
  LSTM              next-day forecast error over a 14-day window, so a
                    slow ramp scores high even when no single day looks
                    extreme

Each model score is scaled by its benign median and 99th percentile,
then combined with fixed weights (IF 0.35, AE 0.35, LSTM 0.30). The
fused score is mapped to 0-100 with risk = 100 * x^2 / (x^2 + 1.5),
where x is the fused score divided by its benign 99th percentile.

All three models train on benign days only (label == 0). With real
data and no labels, use train.py --fit-until to fit on a known-clean
window instead. Torch is imported lazily so the Isolation Forest path
works without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .features import FEATURES, user_sequences

# Features with heavy right tails: log-compress before scaling.
LOG_FEATURES = {
    "file_volume_mb", "files_opened", "files_copied", "files_deleted",
    "email_count", "external_emails", "large_attach_mb",
    "session_max_min", "late_session_min",
}

WEIGHTS = {"if": 0.35, "ae": 0.35, "lstm": 0.30}
WINDOW = 14


def _prep(df: pd.DataFrame) -> np.ndarray:
    x = df[FEATURES].to_numpy(dtype=float)
    for j, name in enumerate(FEATURES):
        if name in LOG_FEATURES:
            x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
    return x


class Ensemble:
    def __init__(self, out_dir: str | Path = "models"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.scaler: RobustScaler | None = None
        self.if_model: IsolationForest | None = None
        self.ae = None          # torch module, built lazily
        self.lstm = None        # torch module, built lazily
        self.p99: dict[str, float] = {}
        self.med: dict[str, float] = {}
        self.fused_p99: float = 1.0

    def _fuse(self, s_if, s_ae, s_lstm):
        """Weighted fusion, renormalised by the sum of active model weights."""
        w = WEIGHTS
        active = w["if"]
        if self.ae is not None:
            active += w["ae"]
        if self.lstm is not None:
            active += w["lstm"]
        return (w["if"] * s_if + w["ae"] * s_ae + w["lstm"] * s_lstm) / max(active, 1e-9)

    # -- training ------------------------------------------------------
    def fit(self, feats: pd.DataFrame, ae_epochs: int = 60,
            lstm_epochs: int = 40) -> dict:
        benign = feats[feats["label"] == 0].reset_index(drop=True)
        x = _prep(benign)
        self.scaler = RobustScaler().fit(x)
        xs = self.scaler.transform(x)

        # Isolation Forest on benign days.
        self.if_model = IsolationForest(
            n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)
        self.if_model.fit(xs)

        # Scores on benign days, for the median / 99th-percentile normalisation.
        if_raw = -self.if_model.score_samples(xs)
        self.p99["if"] = float(np.percentile(if_raw, 99))
        self.med["if"] = float(np.median(if_raw))

        torch_ok = self._fit_torch(benign, xs, ae_epochs, lstm_epochs)

        # Calibrate the fused score on benign days: a benign day at its
        # 99th percentile maps to risk 40; 2.5x that maps to 100.
        s_if, s_ae, s_lstm = self._raw_scores(benign, xs)
        fused_benign = self._fuse(s_if, s_ae, s_lstm)
        self.fused_p99 = float(np.percentile(fused_benign, 99))

        joblib.dump({"scaler": self.scaler, "if": self.if_model,
                     "p99": self.p99, "med": self.med, "weights": WEIGHTS,
                     "fused_p99": self.fused_p99},
                    self.out_dir / "ensemble.joblib")
        return {"torch": torch_ok, "benign_days": len(benign),
                "p99": self.p99, "fused_p99": self.fused_p99}

    def _fit_torch(self, benign: pd.DataFrame, xs: np.ndarray,
                   ae_epochs: int, lstm_epochs: int) -> bool:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            return False
        torch.manual_seed(42)
        device = "cpu"
        n_feat = xs.shape[1]

        class Autoencoder(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(),
                                         nn.Linear(32, 8), nn.ReLU())
                self.dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(),
                                         nn.Linear(32, d))

            def forward(self, x):
                return self.dec(self.enc(x))

        class SeqModel(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.lstm = nn.LSTM(d, 32, batch_first=True)
                self.head = nn.Linear(32, d)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        # -- autoencoder -------------------------------------------------
        self.ae = Autoencoder(n_feat)
        xt = torch.tensor(xs, dtype=torch.float32)
        opt = torch.optim.Adam(self.ae.parameters(), lr=1e-3, weight_decay=1e-5)
        lossf = nn.MSELoss()
        self.ae.train()
        for _ in range(ae_epochs):
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), 64):
                b = xt[perm[i:i + 64]]
                opt.zero_grad()
                loss = lossf(self.ae(b), b)
                loss.backward()
                opt.step()
        self.ae.eval()
        with torch.no_grad():
            recon = ((self.ae(xt) - xt) ** 2).mean(dim=1).numpy()
        self.p99["ae"] = float(np.percentile(recon, 99))
        self.med["ae"] = float(np.median(recon))
        torch.save(self.ae.state_dict(), self.out_dir / "autoencoder.pt")

        # -- LSTM next-day forecaster ------------------------------------
        # Needs enough (window -> next day) pairs to learn anything. With
        # fewer than 50, the forecasts are noise, so the LSTM stays off
        # and the other two models carry the score. Small real
        # deployments hit this: a 3-user, 20-day log has almost no pairs.
        seqs = user_sequences(benign, window=WINDOW)
        pairs_x, pairs_y = [], []
        if seqs:
            # Build (window -> next day) pairs, scaled the same way.
            xs_by_user: dict[str, np.ndarray] = {}
            for user, g in benign.groupby("user"):
                xs_by_user[user] = self.scaler.transform(_prep(g.sort_values("day")))
            for user, arr in xs_by_user.items():
                for i in range(WINDOW, len(arr)):
                    pairs_x.append(arr[i - WINDOW:i])
                    pairs_y.append(arr[i])
        if len(pairs_x) >= 50:
            self.lstm = SeqModel(n_feat)
            px = torch.tensor(np.stack(pairs_x), dtype=torch.float32)
            py = torch.tensor(np.stack(pairs_y), dtype=torch.float32)
            opt = torch.optim.Adam(self.lstm.parameters(), lr=1e-3, weight_decay=1e-5)
            self.lstm.train()
            for _ in range(lstm_epochs):
                perm = torch.randperm(len(px))
                for i in range(0, len(px), 64):
                    b, yb = px[perm[i:i + 64]], py[perm[i:i + 64]]
                    opt.zero_grad()
                    loss = lossf(self.lstm(b), yb)
                    loss.backward()
                    opt.step()
            self.lstm.eval()
            with torch.no_grad():
                err = ((self.lstm(px) - py) ** 2).mean(dim=1).numpy()
            self.p99["lstm"] = float(np.percentile(err, 99))
            self.med["lstm"] = float(np.median(err))
            torch.save(self.lstm.state_dict(), self.out_dir / "lstm.pt")
        else:
            print(f"lstm skipped: {len(pairs_x)} training pairs, need 50")
        return True

    # -- scoring ---------------------------------------------------------
    def load(self) -> "Ensemble":
        bundle = joblib.load(self.out_dir / "ensemble.joblib")
        self.scaler = bundle["scaler"]
        self.if_model = bundle["if"]
        self.p99 = bundle["p99"]
        self.med = bundle.get("med", {})
        self.fused_p99 = bundle.get("fused_p99", 1.0)
        try:
            import torch
            import torch.nn as nn
            n_feat = len(FEATURES)

            class Autoencoder(nn.Module):
                def __init__(self, d: int):
                    super().__init__()
                    self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(),
                                             nn.Linear(32, 8), nn.ReLU())
                    self.dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(),
                                             nn.Linear(32, d))

                def forward(self, x):
                    return self.dec(self.enc(x))

            class SeqModel(nn.Module):
                def __init__(self, d: int):
                    super().__init__()
                    self.lstm = nn.LSTM(d, 32, batch_first=True)
                    self.head = nn.Linear(32, d)

                def forward(self, x):
                    out, _ = self.lstm(x)
                    return self.head(out[:, -1, :])

            ae_path = self.out_dir / "autoencoder.pt"
            if ae_path.exists():
                self.ae = Autoencoder(n_feat)
                self.ae.load_state_dict(torch.load(ae_path, map_location="cpu"))
                self.ae.eval()
            lstm_path = self.out_dir / "lstm.pt"
            if lstm_path.exists():
                self.lstm = SeqModel(n_feat)
                self.lstm.load_state_dict(torch.load(lstm_path, map_location="cpu"))
                self.lstm.eval()
        except ImportError:
            pass
        return self

    def _raw_scores(self, feats: pd.DataFrame, xs: np.ndarray | None = None):
        """Per-model 0-1 scores for each row of feats.

        Each score is (raw - benign median) / (benign p99 - benign median),
        clipped to [0, 3] and rescaled to [0, 1]. A score of 1/3 means "at
        the benign 99th percentile"; 1.0 means 3x that gap above the median.
        """
        def _scale(raw: np.ndarray, key: str) -> np.ndarray:
            med = self.med.get(key, 0.0)
            spread = max(self.p99.get(key, 1.0) - med, 1e-9)
            return np.clip((raw - med) / spread, 0, 3) / 3

        if xs is None:
            xs = self.scaler.transform(_prep(feats))
        if_raw = -self.if_model.score_samples(xs)
        s_if = _scale(if_raw, "if")

        n = len(feats)
        s_ae = np.zeros(n)
        s_lstm = np.zeros(n)
        if self.ae is not None:
            import torch
            with torch.no_grad():
                xt = torch.tensor(xs, dtype=torch.float32)
                recon = ((self.ae(xt) - xt) ** 2).mean(dim=1).numpy()
            s_ae = _scale(recon, "ae")
        if self.lstm is not None:
            import torch
            seq_scores = np.zeros(n)
            seq_counts = np.zeros(n)
            grouped = {u: g for u, g in feats.groupby("user")}
            with torch.no_grad():
                for user, g in grouped.items():
                    arr = self.scaler.transform(_prep(g.sort_values("day")))
                    idxs = g.sort_values("day").index.to_numpy()
                    for i in range(WINDOW, len(arr)):
                        win = torch.tensor(arr[i - WINDOW:i],
                                           dtype=torch.float32).unsqueeze(0)
                        pred = self.lstm(win).numpy()[0]
                        err = float(np.mean((pred - arr[i]) ** 2))
                        j = idxs[i]
                        seq_scores[j] += err
                        seq_counts[j] += 1
            nz = seq_counts > 0
            err = np.where(nz, seq_scores / np.maximum(seq_counts, 1), 0.0)
            s_lstm = _scale(err, "lstm")
        return s_if, s_ae, s_lstm

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Score every row. Returns feats plus if/ae/lstm/risk/threat columns."""
        out = feats.copy().reset_index(drop=True)
        s_if, s_ae, s_lstm = self._raw_scores(out)
        out["score_if"] = s_if
        out["score_ae"] = s_ae
        out["score_lstm"] = s_lstm
        fused = self._fuse(s_if, s_ae, s_lstm)
        out["score_fused"] = fused
        # Calibrated 0-100: x = fused / benign-99th-percentile, then
        # risk = 100 * x^2 / (x^2 + 1.5). A benign day at its 99th
        # percentile scores 40; the worst days spread across 85-95
        # instead of all tying at 100.
        f99 = max(self.fused_p99, 1e-9)
        x = fused / f99
        out["risk_score"] = (100 * x * x / (x * x + 1.5)).round(1)
        out["threat_level"] = pd.cut(
            out["risk_score"], bins=[-1, 39, 59, 79, 100],
            labels=["Low", "Medium", "High", "Critical"])
        out["threat_level"] = out["threat_level"].astype(str)
        return out
