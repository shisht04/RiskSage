"""FastAPI backend. Serves the data shapes the Vercel dashboard already
renders (riskScore, threatLevel, shapFactors, history14d, fileVolumeMb,
baselineMb, afterHoursLogins, usbEvents, externalEmails), so the
frontend only needs a fetch layer pointing at these endpoints.

Endpoints:
  GET  /health
  GET  /api/users            user summaries, highest risk first
  GET  /api/users/{user_id}  full detail: 14-day history, SHAP, alerts,
                             per-model scores, channel deviation
  GET  /api/alerts           all Medium+ alerts, newest first
  GET  /api/stats            counts, trend, model card numbers
  GET  /api/models           the three models and their fusion weights
  GET  /api/evaluation       measured metrics on the loaded corpus
                             (per-model AUC, recall, FPR, F1, ROC curves)
  POST /api/ingest           accept raw events, rescore, return new alerts
  POST /api/actions           record an analyst action (audit trail)
  GET  /api/events/stream    SSE feed of live (simulated) events
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score, roc_curve

from .explain import _fmt_value, describe_alert, explain_row, fit_surrogate
from .features import FEATURES, build_features
from .models import Ensemble

BASE = Path(__file__).resolve().parents[1]
# Default layout: data/ and models/ sit next to backend/ in the repo.
# Railway's build runs in a separate container and only the app directory
# survives into the runtime image, so files generated outside it (for
# example ../data) are lost. On Railway the build generates into backend/
# itself and these variables point the app at that copy.
DATA = Path(os.environ.get("RISKSAGE_DATA_DIR") or BASE.parent / "data")
MODELS_DIR = Path(os.environ.get("RISKSAGE_MODELS_DIR") or BASE.parent / "models")

STATE: dict = {}


def _initials(name: str) -> str:
    parts = name.split()
    return "".join(p[0] for p in parts[:2]).upper()


def _event_summaries(data_dir: Path) -> dict:
    """Per (user, day) grounded details for alert text.

    Largest external email, largest file copy, unknown USB devices.
    """
    raw = data_dir / "raw"
    out: dict[tuple, dict] = {}
    try:
        mail = pd.read_csv(raw / "email.csv")
        mail["day"] = pd.to_datetime(mail["date"], format="%m/%d/%Y %H:%M:%S").dt.date.astype(str)
        ext = mail[mail["external"] == 1]
        for (user, day), g in ext.groupby(["user", "day"]):
            i = g["size_mb"].idxmax()
            out.setdefault((user, day), {})["email"] = {
                "to": g.loc[i, "to"], "size_mb": float(g.loc[i, "size_mb"])}
    except Exception:
        pass
    try:
        files = pd.read_csv(raw / "file.csv")
        files["day"] = pd.to_datetime(files["date"], format="%m/%d/%Y %H:%M:%S").dt.date.astype(str)
        copies = files[files["activity"] == "File Copy"]
        for (user, day), g in copies.groupby(["user", "day"]):
            i = g["size_mb"].idxmax()
            out.setdefault((user, day), {})["copy"] = {
                "filename": g.loc[i, "filename"], "size_mb": float(g.loc[i, "size_mb"])}
    except Exception:
        pass
    try:
        dev = pd.read_csv(raw / "device.csv")
        dev["day"] = pd.to_datetime(dev["date"], format="%m/%d/%Y %H:%M:%S").dt.date.astype(str)
        unk = dev[(dev["activity"] == "Connect") & (dev["known_device"] == 0)]
        for (user, day), g in unk.groupby(["user", "day"]):
            out.setdefault((user, day), {})["usb"] = sorted(set(g["device"]))
    except Exception:
        pass
    return out


def _roc_points(y: np.ndarray, s: np.ndarray, n: int = 12) -> list[dict]:
    """Sampled ROC curve points (fpr%, tpr%), for the dashboard chart."""
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return [{"fpr": round(float(fpr[i] * 100), 1),
             "tpr": round(float(tpr[i] * 100), 1)} for i in idx]


def _model_metrics(y: np.ndarray, s: np.ndarray, flagged: np.ndarray) -> dict:
    """AUC, recall (detection rate), FPR and F1 at the flagged threshold."""
    tp = int(((flagged == 1) & (y == 1)).sum())
    fp = int(((flagged == 1) & (y == 0)).sum())
    fn = int(((flagged == 0) & (y == 1)).sum())
    tn = int(((flagged == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    return {
        "auc": round(float(roc_auc_score(y, s)), 3) if len(set(y)) > 1 else None,
        "detectionRate": round(rec * 100, 1),
        "falsePositiveRate": round(fpr * 100, 1),
        "f1Score": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
    }


def _compute_evaluation(scored: pd.DataFrame) -> dict:
    """Measured metrics on the loaded corpus. No labels, no metrics.

    The ensemble is judged at its operating point (risk >= 60). Each
    single model is judged at its own benign-99th-percentile threshold
    (its 0-1 score >= 1/3), the point where it first calls a day odd.
    """
    y = scored["label"].to_numpy(dtype=int)
    n_pos = int(y.sum())
    if n_pos == 0 or len(set(y)) < 2:
        return {"hasLabels": False,
                "note": "No labelled attack days in this data, so "
                        "detection rates cannot be measured."}
    ens_flag = (scored["risk_score"] >= 60).to_numpy(dtype=int)
    models = []
    sampled = {}
    for key, col, name, role in [
            ("ensemble", "risk_score", "RiskSage Ensemble",
             "Weighted fusion + SHAP attribution"),
            ("lstm", "score_lstm", "LSTM Sequence",
             "Gradual multi-day behavioral drift"),
            ("autoencoder", "score_ae", "Autoencoder",
             "Reconstruction error on feature combinations"),
            ("isolation_forest", "score_if", "Isolation Forest",
             "Sudden single-session point outliers")]:
        s = scored[col].to_numpy(dtype=float)
        if key == "ensemble":
            flag = ens_flag
        else:
            flag = (s >= 1 / 3).astype(int)
        m = _model_metrics(y, s, flag)
        m.update({"key": key, "model": name, "focus": role})
        models.append(m)
        sampled[key] = _roc_points(y, s)
    # One shared false-positive axis for the chart: union of the
    # sampled points, each model's true-positive rate interpolated.
    axis = sorted({p["fpr"] for pts in sampled.values() for p in pts})
    merged = []
    for fpr in axis:
        row = {"fpr": fpr}
        for key, pts in sampled.items():
            xs = [p["fpr"] for p in pts]
            ys = [p["tpr"] for p in pts]
            row[key] = round(float(np.interp(fpr, xs, ys)), 1)
        merged.append(row)
    return {
        "hasLabels": True,
        "corpus": {
            "users": int(scored["user"].nunique()),
            "days": int(scored["day"].nunique()),
            "rows": len(scored),
            "maliciousDays": n_pos,
        },
        "threshold": 60,
        "models": models,
        "rocCurves": merged,
    }


def _measure_latency(ensemble: Ensemble, scored: pd.DataFrame) -> dict:
    """Score the corpus once and time each model. ms per user-day.

    Timed on this machine at startup, so the numbers are real for
    wherever the API runs, not copied from a paper.
    """
    import time
    feats = scored.copy()
    t0 = time.perf_counter()
    ensemble._raw_scores(feats)
    total = (time.perf_counter() - t0) * 1000 / max(len(feats), 1)
    return {"ensembleMsPerDay": round(total, 2),
            "rowsTimed": len(feats)}


def _event_counts(data_dir: Path) -> dict:
    """Raw event counts by log kind, straight from the CSVs."""
    counts = {}
    total = 0
    for kind in ("logon", "file", "email", "device", "http"):
        try:
            n = sum(1 for _ in open(data_dir / "raw" / f"{kind}.csv")) - 1
        except Exception:
            n = 0
        counts[kind] = max(n, 0)
        total += counts[kind]
    counts["total"] = total
    return counts


def _load_state() -> None:
    users = {u["user_id"]: u for u in json.loads((DATA / "users.json").read_text())}
    scored = pd.read_csv(DATA / "scored.csv")
    scored["day"] = pd.to_datetime(scored["day"]).dt.date
    ensemble = Ensemble(MODELS_DIR).load()
    _, explainer = fit_surrogate(scored)
    benign = scored[scored["label"] == 0]
    STATE.update({
        "users": users,
        "scored": scored,
        "explainer": explainer,
        "events": _event_summaries(DATA),
        "ensemble": ensemble,
        "evaluation": _compute_evaluation(scored),
        "latency": _measure_latency(ensemble, scored),
        "eventCounts": _event_counts(DATA),
        "benignMed": benign[FEATURES].median(numeric_only=True).to_dict(),
        "benignP99": benign[FEATURES].quantile(0.99, numeric_only=True).to_dict(),
    })


def _alerts_for_user(user_id: str) -> list[dict]:
    scored = STATE["scored"]
    g = scored[(scored["user"] == user_id) & (scored["risk_score"] >= 40)]
    g = g.sort_values("day", ascending=False)
    alerts = []
    for _, row in g.iterrows():
        day = row["day"].isoformat()
        factors = explain_row(STATE["explainer"], row, top_k=4)
        detail = describe_alert(row, factors)
        ev = STATE["events"].get((user_id, day), {})
        title = "File Access" if row["files_copied"] > 5 else (
            "Email" if row["external_emails"] >= 5 else (
                "Privilege Scope" if row["privilege_retries"] >= 4 else
                "Unusual Activity"))
        target = ""
        if "email" in ev:
            target = ev["email"]["to"]
            detail += f" Largest external mail: {ev['email']['size_mb']:.1f} MB to {target}."
        if "usb" in ev:
            target = target or ", ".join(ev["usb"])
            detail += f" Unknown device: {', '.join(ev['usb'])}."
        if "copy" in ev and row["files_copied"] > 5:
            detail += f" Largest copy: {ev['copy']['filename'].split('/')[-1]} ({ev['copy']['size_mb']:.1f} MB)."
        alerts.append({
            "id": f"AL-{user_id[-4:]}-{day}",
            "userId": user_id,
            "day": day,
            "severity": row["threat_level"],
            "title": title,
            "detail": detail,
            "target": target,
            "riskScore": float(row["risk_score"]),
            "shapFactors": factors,
        })
    return alerts


def _user_summary(user_id: str) -> dict:
    u = STATE["users"][user_id]
    scored = STATE["scored"]
    g = scored[scored["user"] == user_id]
    last14 = g.sort_values("day").tail(14)
    worst = last14.loc[last14["risk_score"].idxmax()] if len(last14) else None
    risk = float(worst["risk_score"]) if worst is not None else 0.0
    level = str(worst["threat_level"]) if worst is not None else "Low"
    return {
        "alertId": f"CERT-{user_id[-4:]}",
        "userId": user_id,
        "name": u["name"],
        "initials": _initials(u["name"]),
        "email": u["email"],
        "department": u["department"],
        "role": u["role"],
        "hostId": u["host"],
        "riskScore": risk,
        "threatLevel": level,
        "status": "Active" if risk >= 60 else ("Watch" if risk >= 40 else "Normal"),
        "lastActive": str(g["day"].max()) if len(g) else "",
    }


CHANNEL_FEATURES = [
    ("Login Hour", "after_hours_logins"),
    ("File Volume", "file_volume_mb"),
    ("USB Activity", "usb_events"),
    ("Email Volume", "external_emails"),
    ("Privilege Scope", "privilege_retries"),
]


def _user_detail(user_id: str) -> dict:
    if user_id not in STATE["users"]:
        raise HTTPException(status_code=404, detail="unknown user")
    summary = _user_summary(user_id)
    scored = STATE["scored"]
    all_days = scored[scored["user"] == user_id].sort_values("day")
    g = all_days.tail(14)
    history = [{
        "day": r["day"].strftime("%b %d"),
        "riskScore": float(r["risk_score"]),
        "fileVolumeMb": round(float(r["file_volume_mb"]), 1),
        "baselineMb": round(float(r["baseline_file_mb"]), 1),
        "afterHoursLogins": int(r["after_hours_logins"]),
        "usbEvents": int(r["usb_events"]),
        "externalEmails": int(r["external_emails"]),
    } for _, r in g.iterrows()]
    worst = g.loc[g["risk_score"].idxmax()] if len(g) else None
    if worst is not None:
        factors = explain_row(STATE["explainer"], worst, top_k=5)
        for f in factors:
            med = STATE["benignMed"].get(f["name"])
            f["baseline"] = _fmt_value(f["name"], med) if med is not None else ""
        base = STATE["explainer"].expected_value
        shap_base = round(float(np.asarray(base).reshape(-1)[0]) / 100.0, 3)
        models = {
            "isolationForest": round(float(worst["score_if"]), 3),
            "autoencoder": round(float(worst["score_ae"]), 3),
            "lstm": round(float(worst["score_lstm"]), 3),
            "ensemble": round(float(
                worst.get("score_fused", worst["risk_score"] / 100.0)), 3),
        }
        p99 = STATE["benignP99"]
        user_med = all_days[FEATURES].median(numeric_only=True).to_dict()
        # 0-100 index: value as a percentage of the benign 99th
        # percentile (100 = at or above it, 0 = none). A typical day
        # scores low; an attack day hits 100 on the channels it abuses.
        deviation = []
        for label, feat in CHANNEL_FEATURES:
            scale = max(float(p99.get(feat, 0)), 1e-9)
            base = min(100.0, float(user_med.get(feat, 0)) / scale * 100)
            obs = min(100.0, float(worst[feat]) / scale * 100)
            deviation.append({"channel": label,
                              "baseline": round(base, 1),
                              "observed": round(obs, 1)})
    else:
        factors, shap_base, models, deviation = [], 0.0, {
            "isolationForest": 0, "autoencoder": 0, "lstm": 0, "ensemble": 0}, []
    summary.update({
        "history14d": history,
        "shapFactors": factors,
        "shapBaseValue": shap_base,
        "models": models,
        "channelDeviation": deviation,
        "alerts": _alerts_for_user(user_id),
    })
    return summary


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_state()
    yield


app = FastAPI(title="RiskSage API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    n = len(STATE.get("users", {}))
    return {"status": "ok", "users": n,
            "torch_models": STATE.get("ensemble") is not None and
            STATE["ensemble"].ae is not None}


@app.get("/api/users")
def list_users():
    users = sorted((STATE["users"] or {}).keys())
    summaries = [_user_summary(u) for u in users]
    summaries.sort(key=lambda s: s["riskScore"], reverse=True)
    return summaries


@app.get("/api/users/{user_id}")
def get_user(user_id: str):
    return _user_detail(user_id)


@app.get("/api/alerts")
def list_alerts(severity: str | None = None):
    all_alerts = []
    for uid in STATE["users"]:
        all_alerts.extend(_alerts_for_user(uid))
    all_alerts.sort(key=lambda a: (a["day"], a["riskScore"]), reverse=True)
    if severity:
        all_alerts = [a for a in all_alerts if a["severity"] == severity]
    return all_alerts


@app.get("/api/stats")
def stats():
    scored = STATE["scored"]
    flagged = scored[scored["risk_score"] >= 60]
    by_day = (flagged.groupby(flagged["day"].astype(str)).size()
              .tail(14).to_dict())
    benign = scored[scored["label"] == 0]
    ratio = {}
    from .features import FEATURES
    for f in FEATURES:
        b = benign[f].mean()
        # Guard: benign means near zero (rare events) would explode the ratio.
        ratio[f] = float(flagged[f].mean() / max(b, 1.0)) if len(flagged) else 0.0
        ratio[f] = min(ratio[f], 999.0)
    top = sorted(ratio.items(), key=lambda kv: -kv[1])[:5]
    return {
        "totalUsers": len(STATE["users"]),
        "usersAtRisk": int(scored[scored["risk_score"] >= 60]["user"].nunique()),
        "criticalCount": int((scored["threat_level"] == "Critical").sum()),
        "alertsTotal": int((scored["risk_score"] >= 40).sum()),
        "avgRisk": round(float(scored["risk_score"].mean()), 1),
        "alertsByDay": by_day,
        "topFeatures": [{"feature": k, "ratio": round(v, 1)} for k, v in top],
        "eventCounts": STATE["eventCounts"],
        "scoringLatencyMsPerDay": STATE["latency"]["ensembleMsPerDay"],
    }


@app.get("/api/evaluation")
def evaluation():
    out = dict(STATE["evaluation"])
    out["scoringLatencyMsPerDay"] = STATE["latency"]["ensembleMsPerDay"]
    return out


class AnalystAction(BaseModel):
    userId: str
    action: str
    note: str = ""


@app.post("/api/actions")
def record_action(a: AnalystAction):
    """Record an analyst's triage action. Nothing here is simulated:
    the action is appended to an audit log the team can read back."""
    from datetime import datetime, timezone
    rec = {"ts": datetime.now(timezone.utc).isoformat(),
           "userId": a.userId, "action": a.action, "note": a.note}
    with open(DATA / "actions.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return {"recorded": True, **rec}


@app.get("/api/models")
def models():
    ens = STATE["ensemble"]
    return {
        "ensemble": "RiskSage Ensemble",
        "method": "Weighted fusion + SHAP attribution",
        "weights": {"isolation_forest": 0.35, "autoencoder": 0.35, "lstm": 0.30},
        "torch_models_loaded": ens.ae is not None and ens.lstm is not None,
        "models": [
            {"name": "Isolation Forest", "role": "Sudden single-session point outliers",
             "weight": 0.35},
            {"name": "Autoencoder", "role": "Reconstruction error on feature combinations",
             "weight": 0.35},
            {"name": "LSTM", "role": "Next-day forecast error over 14-day sequences",
             "weight": 0.30},
        ],
    }


INGEST_SCHEMAS = {
    "logon": ["id", "date", "user", "pc", "activity"],
    "file": ["id", "date", "user", "pc", "filename", "activity", "size_mb"],
    "email": ["id", "date", "user", "pc", "from", "to", "cc", "bcc", "size_mb", "attachments", "external"],
    "device": ["id", "date", "user", "pc", "activity", "device", "known_device"],
    "http": ["id", "date", "user", "pc", "url", "rare_domain"],
}


class IngestBatch(BaseModel):
    events: list[dict]


@app.post("/api/ingest")
def ingest(batch: IngestBatch):
    """Accept raw events, append them to the logs, rescore, return new alerts."""
    import csv
    accepted = 0
    affected: set[str] = set()
    for ev in batch.events:
        kind = ev.get("kind")
        if kind not in INGEST_SCHEMAS:
            continue
        path = DATA / "raw" / f"{kind}.csv"
        cols = INGEST_SCHEMAS[kind]
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            row = {c: ev.get(c, "") for c in cols}
            if not row.get("id"):
                row["id"] = _next_id(path)
            w.writerow(row)
        accepted += 1
        affected.add(str(ev.get("user", "")))
    # Full rescore (fast at this scale: ~3 s for the whole corpus).
    feats = build_features(DATA)
    feats.to_csv(DATA / "features.csv", index=False)
    scored = STATE["ensemble"].score(feats)
    scored.to_csv(DATA / "scored.csv", index=False)
    _load_state()
    new_alerts = []
    for uid in affected:
        if uid in STATE["users"]:
            new_alerts.extend(_alerts_for_user(uid)[:3])
    return {"accepted": accepted, "affected_users": sorted(affected),
            "alerts": new_alerts}


def _next_id(path: Path) -> int:
    try:
        df = pd.read_csv(path, usecols=["id"])
        return int(df["id"].max()) + 1
    except Exception:
        return 1


@app.get("/api/events/stream")
async def event_stream():
    from .stream import live_events
    users = list(STATE["users"].values())

    async def gen():
        for ev in live_events(users):
            yield f"data: {json.dumps(ev)}\n\n"
            await asyncio.sleep(2)

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("risksage.api:app", host="0.0.0.0", port=8000, reload=False)
