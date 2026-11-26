# RiskSage — AI-based insider threat detection

An ensemble anomaly-detection system that flags risky behaviour by people
inside an organisation (data exfiltration, privilege misuse, unusual
access patterns, sabotage) from user activity logs, with a plain-English
explanation for every alert a security analyst can act on.

- **Backend:** FastAPI (`backend/`)
- **Frontend:** React dashboard (already deployed separately on Vercel)
- **Models:** Isolation Forest + Autoencoder + LSTM, weighted fusion,
  SHAP explanations via a gradient-boosting surrogate
- **Streaming:** Kafka producer/consumer, with a built-in simulator when
  no broker is available

## How it works

```
raw logs (logon / file / email / device / http, CERT format)
        |
        v
per-user-per-day features (17 behavioural features)
        |
        +---> Isolation Forest  (sudden single-day outliers)     w=0.35
        +---> Autoencoder       (odd feature combinations)        w=0.35
        +---> LSTM              (14-day sequence forecast error)  w=0.30
        |
        v
fused score -> calibrated 0-100 risk -> threat level
        |
        v
SHAP surrogate -> top contributing features per alert
        |
        v
FastAPI -> React dashboard (alerts, risk scores, explanations)
```

Risk calibration: each model score is normalised by its benign median and
99th percentile, fused with the weights above, then mapped to 0-100 with
`risk = 100 * x^2 / (x^2 + 1.5)` where `x = fused / benign-99th-percentile`.
A benign day at its 99th percentile scores 40; the worst days land at
85-90. Threat levels: Low <40, Medium 40-59, High 60-79, Critical 80+.

## Quickstart

```bash
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# PyTorch (CPU) — needed for the autoencoder and LSTM:
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

# 1. Generate the synthetic corpus (60 users, 30 days, 5 attack scenarios)
.venv/bin/python -m risksage.data_gen ../data

# 2. Build features
.venv/bin/python -m risksage.features ../data ../data/features.csv

# 3. Train the ensemble and score every user-day
.venv/bin/python scripts/train.py ../data ../models

# 4. Evaluate against ground truth
.venv/bin/python scripts/evaluate.py ../data

# 5. Run the API
.venv/bin/python run.py        # http://127.0.0.1:8000, docs at /docs
```

## Data

The real CMU CERT insider-threat dataset (r6.2) is licence-gated, so the
project ships a deterministic synthetic generator (`risksage/data_gen.py`,
seed 42) that produces logs in CERT's format: `logon.csv`, `file.csv`,
`email.csv`, `device.csv`, `http.csv`, plus `users.json` and
`ground_truth.json`.

Corpus: 60 users, 30 days (2026-10-28 to 2026-11-26), 110,645 events,
26 malicious user-days across 5 scripted scenarios:

| scenario | what happens |
|---|---|
| exfil_ramp | 10-day ramp: file volume 55 MB -> 408 MB, external mail 1 -> 18/day, after-hours logons |
| privilege_misuse | 4-11 failed privilege-elevation attempts per day |
| sabotage | 219 files deleted in one off-hours session |
| offhours_vpn | midnight VPN sessions with large downloads |
| usb_exfil | unknown USB device mounted, bulk copies to removable media |

## Evaluation (held-out ground truth, 1,346 user-days)

| threshold | precision | recall | F1 |
|---|---:|---:|---:|
| risk >= 40 | 0.650 | 1.000 | 0.788 |
| risk >= 60 | 0.889 | 0.923 | 0.906 |
| risk >= 80 | 0.909 | 0.769 | 0.833 |

ROC-AUC: **0.999**. Recall per scenario at risk >= 60: exfiltration 8/9,
privilege misuse 5/5, sabotage 3/3, USB exfiltration 4/4, off-hours VPN
4/5. Worst-day risk per scenario: 86.9-89.4.

Missed: the first day of the exfiltration ramp (49.4 — barely above
baseline, which is the point of a slow ramp) and one quiet off-hours day
with no file activity (48.0). False positives at >= 60: three, of which
two are post-midnight spill-over from the final attack sessions (activity
that started on 2026-11-26 and ran past midnight), and one genuinely
benign but unusual day (67.4).

For comparison, Isolation Forest alone reaches only 1/26 malicious days
at risk >= 60 — the autoencoder and LSTM do the heavy lifting, which is
why the ensemble matters and why the paper's graph + sequence framing
(see `docs/`) is the right justification for the design.

## API

| method | endpoint | what it returns |
|---|---|---|
| GET | `/health` | status, user count, whether torch models loaded |
| GET | `/api/users` | user summaries, highest risk first |
| GET | `/api/users/{user_id}` | detail: 14-day history, SHAP factors, alerts |
| GET | `/api/alerts` | all Medium+ alerts, newest first (`?severity=`) |
| GET | `/api/stats` | counts, alert trend, top features |
| GET | `/api/models` | the three models, weights, load status |
| POST | `/api/ingest` | accept raw events, rescore, return new alerts |
| GET | `/api/events/stream` | SSE feed of live (simulated) events |

Full request/response shapes and a drop-in fetch layer for the Vercel
frontend: see [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md).

## Streaming (Kafka)

Set `RISKSAGE_KAFKA_BOOTSTRAP` (e.g. `localhost:9092`) and run:

```bash
.venv/bin/python -m risksage.stream produce   # publish live events
.venv/bin/python -m risksage.stream consume   # forward them to /api/ingest
```

With no broker set, the API's SSE feed uses the built-in simulator, so
the dashboard's live view works with zero infrastructure.

## Project layout

```
risksage/
  README.md
  backend/
    requirements.txt
    run.py                  # uvicorn entrypoint
    risksage/
      data_gen.py           # synthetic CERT-style logs + scenarios
      features.py           # per-user-per-day features
      models.py             # IF + autoencoder + LSTM ensemble
      explain.py            # SHAP surrogate explainer
      stream.py             # Kafka + simulator
      api.py                # FastAPI app
    scripts/
      train.py  evaluate.py
  data/                     # generated corpus (not committed)
  docs/
    API_CONTRACT.md
  models/                   # trained artifacts (not committed)
```

## Notes and limitations

- All data is synthetic, generated in CERT's format; no real user data,
  no real credentials, no PII. Swap `data/raw/*.csv` for real logs (or
  the licensed CERT r6.2 files) and the pipeline runs unchanged.
- SHAP values come from a gradient-boosting surrogate trained to mimic
  the fused risk score, not from the ensemble directly — this is stated
  in the API response (`explainer: "shap-surrogate-hgb"`).
- The LSTM scores a day from its trailing 14-day window, so a user's
  first 14 days have no sequence score (the other two models still apply).
- Research grounding: "Insider Threat Detection Using GCN and Bi-LSTM
  with Explicit and Implicit Graph Representations", IEEE Transactions on
  Artificial Intelligence. The graph (GCN) component is design
  justification for modelling user-entity relationships; this build
  implements the sequence side (Bi-LSTM -> LSTM forecaster) plus the
  tabular ensemble, which is what the data supports here.
