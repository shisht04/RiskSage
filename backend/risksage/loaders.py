"""Load real logs into the raw format the rest of RiskSage reads.

Two ways in:

  cert    The CMU CERT insider threat files (r6.2): logon.csv, file.csv,
          email.csv, device.csv, http.csv, plus ldap.csv for the user
          list. The dataset is licence gated, you request it from CMU.
          Run: python -m risksage.loaders cert <cert_dir> <out_dir>

  generic Your own CSVs, with a JSON mapping file that says which column
          is which. Run: python -m risksage.loaders generic mapping.json <out_dir>

Either way the output is the same raw/ layout the pipeline already
reads, so after loading you just run features, train, and the API.
Nothing downstream changes.

What real CERT data does and does not give you:

  - file.csv has no file size and no activity column. Every row becomes
    a File Open, and size comes from the length of the content field,
    which is a rough lower bound. files_copied and files_deleted stay
    zero on CERT data, so detection leans on volume, mail, hours, USB
    and domains instead. Say so in your report, do not pretend otherwise.
  - device.csv has no device id, so every device counts as known and
    unknown_usb stays zero unless your own logs carry a device id.
  - email size is in bytes in CERT. The loader converts it to MB.
  - External mail is decided by domain: anything not under the org
    domain counts as external. If you do not pass --org-domain, the
    loader guesses it from the most common sender domain.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

RAW_SCHEMAS = {
    "logon": ["id", "date", "user", "pc", "activity"],
    "file": ["id", "date", "user", "pc", "filename", "activity", "size_mb"],
    "email": ["id", "date", "user", "pc", "from", "to", "cc", "bcc",
              "size_mb", "attachments", "external"],
    "device": ["id", "date", "user", "pc", "activity", "device", "known_device"],
    "http": ["id", "date", "user", "pc", "url", "rare_domain"],
}

OUT_FMT = "%m/%d/%Y %H:%M:%S"


def _parse_dates(series: pd.Series, date_format: str | None = None) -> pd.Series:
    if date_format:
        return pd.to_datetime(series, format=date_format, errors="coerce")
    try:
        return pd.to_datetime(series, format=OUT_FMT, errors="raise")
    except Exception:
        return pd.to_datetime(series, errors="coerce")


def _domain(addr: str) -> str:
    addr = str(addr or "").strip()
    if "@" in addr:
        return addr.rsplit("@", 1)[-1].lower()
    return ""


def _url_domain(url: str) -> str:
    try:
        return urlparse(str(url)).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


def _write_raw(out_dir: Path, kind: str, df: pd.DataFrame) -> int:
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for col in RAW_SCHEMAS[kind]:
        if col not in df.columns:
            df[col] = ""
    df = df[RAW_SCHEMAS[kind]]
    df.to_csv(raw / f"{kind}.csv", index=False)
    return len(df)


def _guess_org_domain(mail: pd.DataFrame) -> str:
    if "from" not in mail.columns or mail.empty:
        return "enterprise.internal"
    doms = mail["from"].dropna().map(_domain)
    doms = doms[doms != ""]
    if doms.empty:
        return "enterprise.internal"
    return str(doms.value_counts().index[0])


def load_cert(cert_dir: str | Path, out_dir: str | Path,
              org_domain: str | None = None,
              allowlist: list[str] | None = None,
              answers: str | Path | None = None) -> dict:
    """Convert CERT r6.2 files to the internal raw layout."""
    cert_dir, out_dir = Path(cert_dir), Path(out_dir)
    allow = {d.lower() for d in (allowlist or [])}
    counts: dict[str, int] = {}
    users_seen: dict[str, dict] = {}

    def _track(df: pd.DataFrame) -> None:
        for user, g in df.groupby("user"):
            users_seen.setdefault(str(user), {})["host"] = str(
                g["pc"].value_counts().index[0])

    # logon
    lg = pd.read_csv(cert_dir / "logon.csv", dtype=str, keep_default_na=False)
    lg["ts"] = _parse_dates(lg["date"])
    lg = lg.dropna(subset=["ts"])
    lg["date"] = lg["ts"].dt.strftime(OUT_FMT)
    lg = lg.rename(columns={"id": "id", "date": "date", "user": "user",
                            "pc": "pc", "activity": "activity"})
    _track(lg)
    counts["logon"] = _write_raw(out_dir, "logon", lg)

    # file: no activity or size in CERT, so every row is a File Open and
    # size is the content length in bytes, converted to MB.
    fl = pd.read_csv(cert_dir / "file.csv", dtype=str, keep_default_na=False)
    fl["ts"] = _parse_dates(fl["date"])
    fl = fl.dropna(subset=["ts"])
    fl["date"] = fl["ts"].dt.strftime(OUT_FMT)
    content = fl.get("content", pd.Series([""] * len(fl), index=fl.index))
    fl["activity"] = "File Open"
    fl["size_mb"] = content.astype(str).str.encode("utf-8").str.len() / 1e6
    _track(fl)
    counts["file"] = _write_raw(out_dir, "file", fl)

    # email: size is bytes in CERT, external is decided by domain.
    em = pd.read_csv(cert_dir / "email.csv", dtype=str, keep_default_na=False)
    em["ts"] = _parse_dates(em["date"])
    em = em.dropna(subset=["ts"])
    em["date"] = em["ts"].dt.strftime(OUT_FMT)
    org = org_domain or _guess_org_domain(em)
    allow.add(org.lower())
    size_bytes = pd.to_numeric(em.get("size", 0), errors="coerce").fillna(0)
    em["size_mb"] = size_bytes / 1e6
    em["attachments"] = pd.to_numeric(em.get("attachments", 0),
                                      errors="coerce").fillna(0).astype(int)
    addrs = pd.concat([em["from"].map(_domain), em["to"].map(_domain),
                       em["cc"].map(_domain), em["bcc"].map(_domain)])
    ext_domains = {d for d in addrs.unique() if d and d not in allow}
    em["external"] = em["to"].map(_domain).isin(ext_domains).astype(int)
    _track(em)
    counts["email"] = _write_raw(out_dir, "email", em)

    # device: CERT has no device id, so everything counts as known.
    dv = pd.read_csv(cert_dir / "device.csv", dtype=str, keep_default_na=False)
    dv["ts"] = _parse_dates(dv["date"])
    dv = dv.dropna(subset=["ts"])
    dv["date"] = dv["ts"].dt.strftime(OUT_FMT)
    dv["device"] = ""
    dv["known_device"] = 1
    _track(dv)
    counts["device"] = _write_raw(out_dir, "device", dv)

    # http: rare means outside the allowlist.
    ht = pd.read_csv(cert_dir / "http.csv", dtype=str, keep_default_na=False)
    ht["ts"] = _parse_dates(ht["date"])
    ht = ht.dropna(subset=["ts"])
    ht["date"] = ht["ts"].dt.strftime(OUT_FMT)
    ht["rare_domain"] = ht["url"].map(_url_domain).map(
        lambda d: 0 if (not d or d in allow) else 1)
    _track(ht)
    counts["http"] = _write_raw(out_dir, "http", ht)

    _write_users(out_dir, cert_dir, users_seen)
    if answers:
        _write_ground_truth(out_dir, answers)
    return {"source": "cert", "org_domain": org, "events": counts,
            "users": len(users_seen)}

def _write_users(out_dir: Path, cert_dir: Path, users_seen: dict) -> None:
    """users.json from ldap.csv when present, else from the logs."""
    users: list[dict] = []
    ldap_path = cert_dir / "ldap.csv"
    if ldap_path.exists():
        ldap = pd.read_csv(ldap_path, dtype=str, keep_default_na=False)
        cols = {c.lower(): c for c in ldap.columns}
        def _col(*names: str) -> str:
            for n in names:
                if n in cols:
                    return cols[n]
            return ""
        uid_c = _col("user_id", "user")
        for _, r in ldap.iterrows():
            uid = str(r[uid_c]) if uid_c else ""
            if not uid:
                continue
            users.append({
                "user_id": uid,
                "name": str(r[_col("employee_name", "name")]) or uid,
                "email": str(r[_col("email")]),
                "department": str(r[_col("department", "functional_unit")]),
                "role": str(r[_col("role")]),
                "host": users_seen.get(uid, {}).get("host", ""),
                "scenario": None, "scenario_start": None,
            })
    if not users:
        for uid, info in sorted(users_seen.items()):
            users.append({
                "user_id": uid, "name": uid, "email": "",
                "department": "", "role": "", "host": info.get("host", ""),
                "scenario": None, "scenario_start": None,
            })
    (out_dir / "users.json").write_text(json.dumps(users, indent=2))


def _write_ground_truth(out_dir: Path, answers: str | Path) -> None:
    """Optional labels file: user,date,scenario (one row per malicious day)."""
    gt = pd.read_csv(answers, dtype=str, keep_default_na=False)
    rows = [{"user": str(r["user"]), "date": str(r["date"]),
             "scenario": str(r.get("scenario", "")), "label": "malicious"}
            for _, r in gt.iterrows()]
    (out_dir / "ground_truth.json").write_text(json.dumps(rows, indent=2))


def load_generic(mapping_path: str | Path, out_dir: str | Path) -> dict:
    """Convert your own CSVs using a mapping file.

    Mapping format (see docs/examples/mapping.json):
      {
        "org_domain": "company.com",
        "allowlist": ["github.com", "stackoverflow.com"],
        "date_format": "%Y-%m-%d %H:%M:%S",
        "sources": {
          "logon": {"file": "auth.csv",
                    "columns": {"date": "timestamp", "user": "username",
                                "pc": "hostname", "activity": "event"},
                    "activity_map": {"login": "Logon", "logout": "Logoff"}},
          "file":  {"file": "files.csv", "columns": {...}},
          "email": {"file": "mail.csv",  "columns": {...}},
          "device": {"file": "usb.csv",  "columns": {...}},
          "http":  {"file": "web.csv",   "columns": {...}}
        }
      }

    Only the kinds you list are loaded. Column names are the internal
    ones (date, user, pc, activity, filename, from, to, cc, bcc, size_mb
    or size_bytes, attachments, device, known_device, url). Anything the
    loader can derive, it derives: external from domains, size_mb from
    size_bytes, rare_domain from the url, known_device defaults to 1.
    """
    mapping = json.loads(Path(mapping_path).read_text())
    out_dir = Path(out_dir)
    base = Path(mapping_path).resolve().parent
    org = mapping.get("org_domain", "enterprise.internal")
    allow = {d.lower() for d in mapping.get("allowlist", [])}
    allow.add(org.lower())
    date_fmt = mapping.get("date_format")
    counts: dict[str, int] = {}
    users_seen: dict[str, dict] = {}

    for kind, spec in mapping.get("sources", {}).items():
        if kind not in RAW_SCHEMAS:
            print(f"skip unknown kind: {kind}")
            continue
        path = Path(spec["file"])
        if not path.is_absolute():
            path = base / path
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        cols = spec.get("columns", {})
        df = df.rename(columns={v: k for k, v in cols.items()})
        if "ts" not in df.columns:
            df["ts"] = _parse_dates(df["date"], date_fmt)
        df = df.dropna(subset=["ts"])
        df["date"] = df["ts"].dt.strftime(OUT_FMT)
        if "activity" in df.columns and spec.get("activity_map"):
            df["activity"] = df["activity"].map(
                lambda a: spec["activity_map"].get(str(a), str(a)))
        if kind == "file" and "size_mb" not in df.columns:
            if "size_bytes" in df.columns:
                df["size_mb"] = pd.to_numeric(
                    df["size_bytes"], errors="coerce").fillna(0) / 1e6
            elif "content" in df.columns:
                df["size_mb"] = df["content"].astype(str).str.encode(
                    "utf-8").str.len() / 1e6
            else:
                df["size_mb"] = 0.0
            df["activity"] = df.get("activity", "File Open")
        if kind == "email":
            if "size_mb" not in df.columns and "size_bytes" in df.columns:
                df["size_mb"] = pd.to_numeric(
                    df["size_bytes"], errors="coerce").fillna(0) / 1e6
            if "external" not in df.columns:
                ext = {d for d in pd.concat([
                    df.get("to", pd.Series(dtype=str)).map(_domain),
                    df.get("from", pd.Series(dtype=str)).map(_domain),
                ]).unique() if d and d not in allow}
                df["external"] = df.get(
                    "to", pd.Series(dtype=str)).map(_domain).isin(ext).astype(int)
            df["attachments"] = pd.to_numeric(
                df.get("attachments", 0), errors="coerce").fillna(0).astype(int)
        if kind == "device":
            df["device"] = df.get("device", "")
            df["known_device"] = pd.to_numeric(
                df.get("known_device", 1), errors="coerce").fillna(1).astype(int)
        if kind == "http" and "rare_domain" not in df.columns:
            df["rare_domain"] = df["url"].map(_url_domain).map(
                lambda d: 0 if (not d or d in allow) else 1)
        for user, g in df.groupby("user"):
            users_seen.setdefault(str(user), {})["host"] = str(
                g["pc"].value_counts().index[0])
        counts[kind] = _write_raw(out_dir, kind, df)

    users = [{"user_id": uid, "name": uid, "email": "", "department": "",
              "role": "", "host": info.get("host", ""),
              "scenario": None, "scenario_start": None}
             for uid, info in sorted(users_seen.items())]
    (out_dir / "users.json").write_text(json.dumps(users, indent=2))
    return {"source": "generic", "org_domain": org, "events": counts,
            "users": len(users_seen)}


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 3 or argv[0] not in ("cert", "generic"):
        print("usage:")
        print("  python -m risksage.loaders cert <cert_dir> <out_dir> "
              "[--org-domain X] [--allowlist file] [--answers file]")
        print("  python -m risksage.loaders generic <mapping.json> <out_dir>")
        sys.exit(2)
    mode = argv[0]
    if mode == "cert":
        cert_dir, out_dir = argv[1], argv[2]
        opts = dict(zip(argv[3::2], argv[4::2]))
        allow = None
        if "--allowlist" in opts:
            allow = [l.strip() for l in Path(opts["--allowlist"]).read_text()
                     .splitlines() if l.strip()]
        result = load_cert(cert_dir, out_dir,
                           org_domain=opts.get("--org-domain"),
                           allowlist=allow,
                           answers=opts.get("--answers"))
    else:
        result = load_generic(argv[1], argv[2])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
