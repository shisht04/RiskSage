"""Feature engineering. Raw logs in, one row per user per day out.

Feature set (dashboard display name in brackets):
  file_volume_mb        [File Volume]        total MB touched that day
  files_opened          [Files Opened]       File Open events
  files_copied          [Files Copied]       File Copy events
  files_deleted         [Files Deleted]      File Delete events
  email_count           [Email Volume]       emails sent
  external_emails       [External Emails]    emails to outside the company
  external_ratio        [External Share]     external / total emails
  large_attach_mb       [Large Attachments]  MB in emails with attachments
  after_hours_logins    [After-Hours Logins] logons before 07:00 or after 21:00
  weekend_login         [Weekend Login]      worked a Saturday/Sunday
  usb_events            [USB Events]         device Connect events
  unknown_usb           [Unknown USB]        Connects from an unknown device
  privilege_retries     [Privilege Retries]  failed elevation attempts
  session_max_min       [Session Duration]   longest session that day, minutes
  late_session_min      [Late Session]       minutes of session past 21:30
  unique_pcs            [Hosts Used]         distinct PCs used
  rare_domain_hits      [Rare Domains]       visits to non-allowlisted sites
  baseline_file_mb      [Baseline Volume]    user's median daily MB, first 14 days

Also emits per-user ordered sequences of daily vectors for the LSTM.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

FEATURES = [
    "file_volume_mb", "files_opened", "files_copied", "files_deleted",
    "email_count", "external_emails", "external_ratio", "large_attach_mb",
    "after_hours_logins", "weekend_login", "usb_events", "unknown_usb",
    "privilege_retries", "session_max_min", "late_session_min",
    "unique_pcs", "rare_domain_hits",
]

DISPLAY = {
    "file_volume_mb": "File Volume",
    "files_opened": "Files Opened",
    "files_copied": "Files Copied",
    "files_deleted": "Files Deleted",
    "email_count": "Email Volume",
    "external_emails": "External Emails",
    "external_ratio": "External Share",
    "large_attach_mb": "Large Attachments",
    "after_hours_logins": "After-Hours Logins",
    "weekend_login": "Weekend Login",
    "usb_events": "USB Events",
    "unknown_usb": "Unknown USB Device",
    "privilege_retries": "Privilege Elevation Retries",
    "session_max_min": "Session Duration",
    "late_session_min": "Late Evening Session",
    "unique_pcs": "Hosts Used",
    "rare_domain_hits": "Rare Domain Visits",
}


# Columns each raw file is expected to have. A missing file just means
# that signal is absent (real deployments often only have auth + mail),
# so _load builds an empty frame instead of failing.
EMPTY_COLS = {
    "logon": ["date", "user", "pc", "activity"],
    "file": ["date", "user", "pc", "filename", "activity", "size_mb"],
    "email": ["date", "user", "pc", "from", "to", "cc", "bcc", "size_mb",
              "attachments", "external"],
    "device": ["date", "user", "pc", "activity", "device", "known_device"],
    "http": ["date", "user", "pc", "url", "rare_domain"],
}


def _load(data_dir: Path) -> dict[str, pd.DataFrame]:
    raw = data_dir / "raw"
    out: dict[str, pd.DataFrame] = {}
    for kind in ("logon", "file", "email", "device", "http"):
        path = raw / f"{kind}.csv"
        df = pd.read_csv(path) if path.exists() else pd.DataFrame(
            columns=EMPTY_COLS[kind])
        try:
            df["ts"] = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S")
        except Exception:
            # Real logs rarely share one date format; let pandas infer it.
            df["ts"] = pd.to_datetime(df["date"])
        df["day"] = df["ts"].dt.date
        out[kind] = df
    return out


def _sessions(logon: pd.DataFrame) -> pd.DataFrame:
    """Longest session per user-day, and minutes past 21:30.

    Pairs each Logon with the next Logoff for the same user and PC.
    """
    rows = []
    lg = logon.sort_values(["user", "pc", "ts"])
    for (user, pc), g in lg.groupby(["user", "pc"]):
        on: pd.Timestamp | None = None
        for _, r in g.iterrows():
            if r["activity"] == "Logon":
                on = r["ts"]
            elif r["activity"] == "Logoff" and on is not None:
                dur = (r["ts"] - on).total_seconds() / 60.0
                late_end = r["ts"].replace(hour=21, minute=30, second=0)
                late = max(0.0, (r["ts"] - late_end).total_seconds() / 60.0)
                rows.append({"user": user, "day": on.date(),
                             "session_min": dur, "late_min": late})
                on = None
    s = pd.DataFrame(rows)
    if s.empty:
        return pd.DataFrame(columns=["user", "day", "session_max_min", "late_session_min"])
    return (s.groupby(["user", "day"])
             .agg(session_max_min=("session_min", "max"),
                  late_session_min=("late_min", "max"))
             .reset_index())


def build_features(data_dir: str | Path) -> pd.DataFrame:
    """Build the per-user-per-day feature table. Returns the DataFrame."""
    data_dir = Path(data_dir)
    d = _load(data_dir)

    file = d["file"]
    f = file.groupby(["user", "day"]).agg(
        file_volume_mb=("size_mb", "sum"),
        files_opened=("activity", lambda s: (s == "File Open").sum()),
        files_copied=("activity", lambda s: (s == "File Copy").sum()),
        files_deleted=("activity", lambda s: (s == "File Delete").sum()),
    ).reset_index()

    mail = d["email"]
    m = mail.groupby(["user", "day"]).agg(
        email_count=("size_mb", "size"),
        external_emails=("external", "sum"),
        large_attach_mb=("size_mb", lambda s: s[mail.loc[s.index, "attachments"] == 1].sum()),
    ).reset_index()
    m["external_ratio"] = (m["external_emails"] / m["email_count"]).fillna(0)

    lg = d["logon"]
    lg["hour"] = lg["ts"].dt.hour
    after = lg[(lg["activity"] == "Logon") &
               ((lg["hour"] < 7) | (lg["hour"] >= 21))]
    a = (after.groupby(["user", "day"]).size()
         .rename("after_hours_logins").reset_index())
    priv = lg[lg["activity"] == "Privilege Elevation Failed"]
    p = (priv.groupby(["user", "day"]).size()
         .rename("privilege_retries").reset_index())
    weekend = lg[lg["activity"] == "Logon"].copy()
    weekend["weekend_login"] = (weekend["ts"].dt.day_of_week >= 5).astype(int)
    w = (weekend.groupby(["user", "day"])["weekend_login"].max().reset_index())

    dev = d["device"]
    conn = dev[dev["activity"] == "Connect"]
    dv = conn.groupby(["user", "day"]).agg(
        usb_events=("activity", "size"),
        unknown_usb=("known_device", lambda s: (s == 0).sum()),
    ).reset_index()

    ht = d["http"]
    h = (ht.groupby(["user", "day"])["rare_domain"]
         .sum().rename("rare_domain_hits").reset_index())

    pcs = pd.concat([d[k][["user", "day", "pc"]] for k in d])
    u = (pcs.groupby(["user", "day"])["pc"].nunique()
         .rename("unique_pcs").reset_index())

    sess = _sessions(lg)

    feats = f
    for other in (m, a, p, w, dv, h, u, sess):
        feats = feats.merge(other, on=["user", "day"], how="outer")
    feats = feats.fillna(0)

    # Per-user baseline: median daily file volume over the first 14 days.
    feats = feats.sort_values(["user", "day"])
    first14 = feats.groupby("user").head(14)
    base = (first14.groupby("user")["file_volume_mb"].median()
            .rename("baseline_file_mb").reset_index())
    feats = feats.merge(base, on="user", how="left")
    feats["baseline_file_mb"] = feats["baseline_file_mb"].fillna(
        feats["file_volume_mb"])

    # Ground-truth label, when present.
    gt_path = data_dir / "ground_truth.json"
    if gt_path.exists():
        gt = pd.DataFrame(json.loads(gt_path.read_text()))
        gt["day"] = pd.to_datetime(gt["date"]).dt.date
        gt["label"] = 1
        feats = feats.merge(gt[["user", "day", "label", "scenario"]],
                            on=["user", "day"], how="left")
        feats["label"] = feats["label"].fillna(0).astype(int)
        feats["scenario"] = feats["scenario"].fillna("")
    else:
        feats["label"] = 0
        feats["scenario"] = ""

    feats["day"] = pd.to_datetime(feats["day"]).dt.date
    # Drop spill-over rows: sessions that run past midnight create events
    # dated after the last logon day. Only drop them when the row has no
    # real activity of its own (a logoff is the only event), so genuinely
    # ingested days with file/email activity still survive.
    last_logon_day = d["logon"].loc[
        d["logon"]["activity"] == "Logon", "day"].max()
    spill = (feats["day"] > last_logon_day) & (
        feats["files_opened"] + feats["files_copied"]
        + feats["email_count"] + feats["after_hours_logins"] == 0)
    feats = feats[~spill]
    return feats.sort_values(["user", "day"]).reset_index(drop=True)


def user_sequences(feats: pd.DataFrame, window: int = 14) -> dict[str, list]:
    """Per-user ordered daily vectors, for the LSTM.

    Returns {user_id: [window-length arrays, ...]}, one sequence ending
    on each day from the `window`-th day onward.
    """
    import numpy as np
    seqs: dict[str, list] = {}
    for user, g in feats.sort_values("day").groupby("user"):
        arr = g[FEATURES].to_numpy(dtype=float)
        if len(arr) < window:
            continue
        seqs[user] = [arr[i - window:i] for i in range(window, len(arr) + 1)]
    return seqs


if __name__ == "__main__":
    import sys
    feats = build_features(sys.argv[1] if len(sys.argv) > 1 else "data")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "data/features.csv")
    feats.to_csv(out, index=False)
    print(f"rows={len(feats)} users={feats['user'].nunique()} "
          f"malicious_days={int(feats['label'].sum())}")
    print(feats[feats['label'] == 1][
        ['user', 'day', 'scenario', 'file_volume_mb',
         'external_emails', 'after_hours_logins']].to_string(index=False))
