# RiskSage API contract (for the frontend)

Base URL: `http://127.0.0.1:8000` locally, or set
`NEXT_PUBLIC_RISKSAGE_API_URL` to wherever the backend is deployed. No
auth in the demo build. CORS is open. Every example below is a real
shape taken from the live API, and the field names match what the
dashboard already renders.

## `GET /api/users`: user summaries, highest risk first

```json
[
  {
    "alertId": "CERT-6539",
    "userId": "CERT-AT6539",
    "name": "Alex Torres",
    "initials": "AT",
    "email": "a.torres@enterprise.internal",
    "department": "R&D",
    "role": "Senior Firmware Engineer",
    "hostId": "PC-RD-0419",
    "riskScore": 89.4,
    "threatLevel": "Critical",
    "status": "Active",
    "lastActive": "2026-11-26"
  }
]
```

`status` is `Active` (risk >= 60), `Watch` (40 to 59) or `Normal`
(below 40).

## `GET /api/users/{user_id}`: full detail

The summary above, plus:

```json
{
  "history14d": [
    {
      "day": "Nov 25",
      "riskScore": 90.2,
      "fileVolumeMb": 407.9,
      "baselineMb": 54.5,
      "afterHoursLogins": 1,
      "usbEvents": 1,
      "externalEmails": 17
    }
  ],
  "shapFactors": [
    { "feature": "External Share", "contribution": 0.28, "value": "58%" },
    { "feature": "File Volume", "contribution": 0.21, "value": "529 MB" }
  ],
  "alerts": [
    {
      "id": "AL-6539-2026-11-26",
      "userId": "CERT-AT6539",
      "day": "2026-11-26",
      "severity": "Critical",
      "title": "File Access",
      "detail": "Anomaly: file volume 322 MB vs a 55 MB baseline; after-hours logon. Largest external mail: 1.9 MB to alex.personal@yahoo.com. Largest copy: doc_7681.pdf (4.9 MB).",
      "target": "alex.personal@yahoo.com",
      "riskScore": 89.4,
      "shapFactors": [ { "feature": "USB Events", "contribution": 0.35, "value": "1" } ]
    }
  ]
}
```

`contribution` is the feature's share of total absolute SHAP value
(0 to 1). The SHAP values come from a gradient-boosting surrogate of
the ensemble, not from the ensemble itself. The API is upfront about
that, and so should any writeup.

## `GET /api/alerts`: all Medium+ alerts, newest first

Same alert objects as above, across all users. Filter with
`?severity=Critical` (also `High`, `Medium`).

## `GET /api/stats`

```json
{
  "totalUsers": 60,
  "usersAtRisk": 6,
  "criticalCount": 23,
  "alertsTotal": 40,
  "avgRisk": 4.5,
  "alertsByDay": { "2026-11-25": 1 },
  "topFeatures": [
    { "feature": "files_copied", "ratio": 13.8 },
    { "feature": "files_deleted", "ratio": 13.5 }
  ]
}
```

`topFeatures[].ratio` is the flagged-days mean divided by the benign
mean for that feature.

## `GET /api/models`

```json
{
  "ensemble": "RiskSage Ensemble",
  "method": "Weighted fusion + SHAP attribution",
  "weights": { "isolation_forest": 0.35, "autoencoder": 0.35, "lstm": 0.30 },
  "torch_models_loaded": true,
  "models": [
    { "name": "Isolation Forest", "role": "Sudden single-session point outliers", "weight": 0.35 },
    { "name": "Autoencoder", "role": "Reconstruction error on feature combinations", "weight": 0.35 },
    { "name": "LSTM", "role": "Next-day forecast error over 14-day sequences", "weight": 0.30 }
  ]
}
```

`torch_models_loaded` is false when the LSTM had too little data to
train, or when torch is not installed. In that case the other models
carry the score, and the weights are renormalised.

## `POST /api/ingest`: send raw events, get new alerts back

This is the live-data path. Send events in the internal raw format
(the same columns as `data/raw/*.csv`) and the API appends them,
rescores, and returns the affected users' top alerts.

```json
// request
{ "events": [
  { "kind": "logon", "date": "11/27/2026 01:30:00", "user": "CERT-AT6539",
    "pc": "PC-RD-0419", "activity": "Logon" },
  { "kind": "email", "date": "11/27/2026 02:15:00", "user": "CERT-AT6539",
    "pc": "PC-RD-0419", "from": "a.torres@enterprise.internal",
    "to": "alex.personal@yahoo.com", "cc": "", "bcc": "",
    "size_mb": 2.8, "attachments": 1, "external": 1 }
] }

// response
{ "accepted": 2, "affected_users": ["CERT-AT6539"], "alerts": [ ... ] }
```

`kind` is one of `logon | file | email | device | http`. Rescoring
takes a few seconds at this scale. For bulk loads, use the loader
(`risksage/loaders.py`) and retrain instead of posting thousands of
events one batch at a time.

## `GET /api/events/stream`: live event feed (SSE)

```
data: {"kind": "email", "user": "CERT-MM8179", "pc": "PC-FN-0953",
       "activity": "Email Sent", "summary": "Maya Moore sent an internal email",
       "risk": "low", "ts": "19:08:37"}
```

One event every ~2 s. `risk` is `low | medium | high`. Simulated when
no Kafka broker is configured; with `RISKSAGE_KAFKA_BOOTSTRAP` set,
the same stream is fed by the Kafka consumer instead.

## Drop-in fetch layer (frontend: `lib/api.ts`)

```ts
const BASE = process.env.NEXT_PUBLIC_RISKSAGE_API_URL ?? "http://127.0.0.1:8000";

export async function getUsers() {
  const r = await fetch(`${BASE}/api/users`);
  if (!r.ok) throw new Error("RiskSage API unreachable");
  return r.json();
}
export async function getUser(userId: string) {
  const r = await fetch(`${BASE}/api/users/${userId}`);
  if (!r.ok) throw new Error("User not found");
  return r.json();
}
export async function getAlerts(severity?: string) {
  const q = severity ? `?severity=${severity}` : "";
  const r = await fetch(`${BASE}/api/alerts${q}`);
  return r.json();
}
export async function getStats() {
  const r = await fetch(`${BASE}/api/stats`);
  return r.json();
}
```

The dashboard's current mock data already uses these exact field
names, so swapping the mock import for these fetchers is the only
change needed. For local development, point
`NEXT_PUBLIC_RISKSAGE_API_URL` at the running backend. For production,
deploy the backend (Render, Railway, or a VM) and set the same
variable in Vercel.
