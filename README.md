# RiskSage

Insider threat detection from user activity logs. It scores every user
for every day, 0 to 100, and explains each high score in plain language
so a security analyst can decide what to do about it. The things it
looks for are data exfiltration, privilege misuse, odd access hours,
and sabotage.

Three models vote, with weights: Isolation Forest (0.35) catches sudden
one-day outliers, an autoencoder (0.35) catches weird combinations of
features, and an LSTM (0.30) watches 14-day sequences, so a slow ramp
scores high even when no single day looks extreme. Each score is
normalised against benign days, fused, then mapped to 0-100. A benign
day at its 99th percentile scores 40. Threat levels are Low under 40,
Medium 40 to 59, High 60 to 79, Critical 80 and up.

Explanations come from SHAP, run on a gradient-boosting surrogate of
the ensemble, because SHAP does not run on the ensemble directly. The
API says that outright instead of pretending otherwise.

## Quickstart

```bash
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# PyTorch (CPU) for the autoencoder and LSTM:
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

# 1. Make the demo data (60 users, 30 days, 5 scripted attacks)
.venv/bin/python -m risksage.data_gen ../data

# 2. Build features, train, score, evaluate
.venv/bin/python -m risksage.features ../data ../data/features.csv
.venv/bin/python scripts/train.py ../data ../models
.venv/bin/python scripts/evaluate.py ../data

# 3. Run the API
.venv/bin/python run.py        # http://127.0.0.1:8000, docs at /docs
```

## Using real data

The demo data is synthetic. The real CMU CERT dataset (r6.2) is
licence gated, you request it from CMU. Either way, the loader in
`risksage/loaders.py` converts real logs into the same raw layout the
pipeline already reads. After loading, the commands above run unchanged.

### CERT r6.2 files

```bash
.venv/bin/python -m risksage.loaders cert /path/to/cert-r6.2 ../data \
    --org-domain company.com
```

It reads `logon.csv`, `file.csv`, `email.csv`, `device.csv`,
`http.csv`, and `ldap.csv` when present, and writes `data/raw/*.csv`
plus `data/users.json`. Optional flags: `--allowlist domains.txt`
(one domain per line, anything else counts as a rare domain),
`--answers labels.csv` (a `user,date,scenario` file, one row per
malicious day, if you have labels).

Try it without any dataset first. There is a small CERT-format sample
in `docs/examples/cert-sample/` (3 fake users, 20 days, one of them
misbehaving). Run the loader on it and the pipeline after it.

```bash
.venv/bin/python -m risksage.loaders cert ../docs/examples/cert-sample /tmp/cert-demo
.venv/bin/python -m risksage.features /tmp/cert-demo /tmp/cert-demo/features.csv
.venv/bin/python scripts/train.py /tmp/cert-demo /tmp/cert-demo-models
```

### Your own CSVs

Write a mapping file that says which column is which. See
`docs/examples/mapping.json` for a full example. Then:

```bash
.venv/bin/python -m risksage.loaders generic mapping.json ../data
```

Only the log kinds you list are loaded. Anything the loader can work
out, it works out: external mail from domains, file size from a
`size_bytes` column or from content length, rare domains from the URL
against your allowlist. If a log kind is missing entirely, its features
just stay zero and the rest of the pipeline still runs.

### Fitting on a clean window

With real data there are no labels, so the models train on everything,
including any attacks hiding in it. That drags the baseline up and the
scores down. If you have a stretch you know is clean, fit on that and
score the rest:

```bash
.venv/bin/python scripts/train.py ../data ../models --fit-until 2026-09-30
```

### Live logs

`POST /api/ingest` takes raw events in the same internal format and
rescores. Point a log shipper at it, or use the Kafka consumer in
`risksage/stream.py` (`RISKSAGE_KAFKA_BOOTSTRAP`, topic
`risksage-events`). Without a broker, the dashboard's live feed runs
off a built-in simulator.

### What real CERT data does not give you

Be straight about this in any writeup. CERT r6.2 `file.csv` has no
file size and no activity column, so every row becomes a File Open and
size comes from content length, which is a rough lower bound. Copy and
delete counts stay zero, so detection leans on volume, mail, hours,
USB, and domains. `device.csv` has no device id, so unknown-USB stays
off. And with very little data the LSTM switches itself off (it needs
at least 50 training sequences) and the other two models carry the
score. Small deployments will see noisier scores than the numbers
below, because the baselines are built from fewer days.

## Results on the demo data

1,346 user-days, 26 malicious, ground truth labelled.

| threshold | precision | recall | F1 |
|---|---:|---:|---:|
| risk >= 40 | 0.650 | 1.000 | 0.788 |
| risk >= 60 | 0.889 | 0.923 | 0.906 |
| risk >= 80 | 0.909 | 0.769 | 0.833 |

ROC-AUC 0.999. Recall per scenario at risk >= 60: exfiltration 8/9,
privilege misuse 5/5, sabotage 3/3, USB exfiltration 4/4, off-hours VPN
4/5. Worst-day risk per scenario: 86.9 to 89.4.

The two misses are the first day of the exfiltration ramp (49.4, barely
above baseline, which is the point of a slow ramp) and one quiet
off-hours day with no file activity (48.0). Three false positives at
>= 60, two of them post-midnight spill-over from the final attack
sessions, one genuinely benign but odd day (67.4).

Isolation Forest on its own catches 1 of the 26 malicious days at
risk >= 60. The autoencoder and LSTM do the heavy lifting, which is
why the ensemble matters.

## API

| method | endpoint | what it returns |
|---|---|---|
| GET | `/health` | status, user count, whether torch models loaded |
| GET | `/api/users` | user summaries, highest risk first |
| GET | `/api/users/{user_id}` | detail: 14-day history, SHAP factors, alerts, per-model scores, channel deviation |
| GET | `/api/alerts` | all Medium+ alerts, newest first (`?severity=`) |
| GET | `/api/stats` | counts, alert trend, top features, event counts |
| GET | `/api/models` | the three models, weights, load status |
| GET | `/api/evaluation` | measured metrics on the loaded corpus (per-model AUC, recall, FPR, F1, ROC curves) |
| POST | `/api/ingest` | accept raw events, rescore, return new alerts |
| POST | `/api/actions` | record an analyst action (audit trail) |
| GET | `/api/events/stream` | SSE feed of live (simulated) events |

Full request and response shapes, plus a drop-in fetch layer for the
frontend: `docs/API_CONTRACT.md`.

## Project layout

```
risksage/
  README.md
  backend/
    requirements.txt
    run.py                  # uvicorn entrypoint
    risksage/
      data_gen.py           # demo data generator (CERT format, seed 42)
      loaders.py            # real data in: CERT r6.2 files, or your own CSVs
      features.py           # per-user-per-day features
      models.py             # IF + autoencoder + LSTM ensemble
      explain.py            # SHAP surrogate explainer
      stream.py             # Kafka + simulator
      api.py                # FastAPI app
    scripts/
      train.py  evaluate.py
  data/                     # generated or loaded corpus (not committed)
  docs/
    API_CONTRACT.md
    examples/               # small CERT-format sample + mapping example
  models/                   # trained artifacts (not committed)
```

## Notes

- All data here is synthetic, in CERT's format. No real user data, no
  real credentials, no PII. Swap `data/raw/*.csv` for real logs (or the
  licensed CERT r6.2 files) and the pipeline runs unchanged.
- The LSTM scores a day from its trailing 14-day window, so a user's
  first 14 days have no sequence score. The other two models still apply.
- The demo corpus: 60 users, 30 days (2026-10-28 to 2026-11-26),
  110,515 events, 26 malicious user-days across 5 scripted scenarios
  (exfiltration ramp, privilege misuse, sabotage, off-hours VPN, USB
  exfiltration). Regenerate it with `data_gen.py`.
- Research grounding: "Insider Threat Detection Using GCN and Bi-LSTM
  with Explicit and Implicit Graph Representations", IEEE Transactions
  on Artificial Intelligence. The graph (GCN) part is design
  justification for modelling user-entity relationships. This build
  implements the sequence side (Bi-LSTM becomes an LSTM forecaster
  here) plus the tabular ensemble, which is what the data supports.
