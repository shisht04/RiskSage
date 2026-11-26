"""RiskSage - FastAPI backend.

Serves the exact data shapes the Vercel dashboard already renders
(riskScore, threatLevel, shapFactors, history14d, fileVolumeMb,
baselineMb, afterHoursLogins, usbEvents, externalEmails), so the
frontend only needs a fetch layer pointing at these endpoints.

Endpoints:
  GET  /health
  GET  /api/users            user summaries, highest risk first
  GET  /api/users/{user_id}  full detail: 14-day history, SHAP, alerts
  GET  /api/alerts           all Medium+ alerts, newest first
  GET  /api/stats            counts, trend, model card numbers
  GET  /api/models           the three models and their fusion weights
  POST /api/ingest           accept raw events, rescore, return new alerts
  GET  /api/events/stream    SSE feed of live (simulated) events
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .explain import describe_alert, explain_row, fit_surrogate
from .features import build_features
from .models import Ensemble

BASE = Path(__file__).resolve().parents[1]
DATA = BASE.parent / "data"
MODELS_DIR = BASE.parent / "models"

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


def _load_state() -> None:
    users = {u["user_id"]: u for u in json.loads((DATA / "users.json").read_text())}
    scored = pd.read_csv(DATA / "scored.csv")
    scored["day"] = pd.to_datetime(scored["day"]).dt.date
    ensemble = Ensemble(MODELS_DIR).load()
    _, explainer = fit_surrogate(scored)
    STATE.update({
        "users": users,
        "scored": scored,
        "explainer": explainer,
        "events": _event_summaries(DATA),
        "ensemble": ensemble,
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


def _user_detail(user_id: str) -> dict:
    if user_id not in STATE["users"]:
        raise HTTPException(status_code=404, detail="unknown user")
    summary = _user_summary(user_id)
    scored = STATE["scored"]
    g = scored[scored["user"] == user_id].sort_values("day").tail(14)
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
    factors = explain_row(STATE["explainer"], worst, top_k=5) if worst is not None else []
    summary.update({
        "history14d": history,
        "shapFactors": factors,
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
    }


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
