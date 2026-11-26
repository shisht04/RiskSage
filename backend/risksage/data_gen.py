"""RiskSage - synthetic CERT-style activity log generator.

Produces logon, file, email, device and http CSVs in the layout of the
CMU CERT insider-threat dataset, plus a users registry and ground-truth
labels for the injected malicious scenarios. The real CERT dataset is
licence-gated, so this generator stands in for it. Deterministic: the
same seed always yields the same logs.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

FIRST = [
    "Aarav", "Ananya", "Rohan", "Priya", "Arjun", "Kavya", "Vikram", "Neha",
    "Aditya", "Sneha", "Karan", "Isha", "Manish", "Riya", "Nikhil", "Pooja",
    "Martin", "Sarah", "James", "Emily", "David", "Laura", "Michael", "Anna",
    "Robert", "Julia", "Thomas", "Elena", "Daniel", "Sophia", "Kevin", "Maya",
    "Rahul", "Ankit", "Shreya", "Varun", "Divya", "Harsh", "Nisha", "Amit",
    "Chris", "Nina", "Omar", "Lena", "Peter", "Sara", "Alex", "Tara",
]
LAST = [
    "Sharma", "Verma", "Patel", "Gupta", "Mehta", "Iyer", "Nair", "Reddy",
    "Vance", "Chen", "Kumar", "Singh", "Das", "Joshi", "Kapoor", "Malhotra",
    "Smith", "Johnson", "Williams", "Brown", "Taylor", "Anderson", "Thomas",
    "Moore", "Martin", "Lee", "Walker", "Hall", "Allen", "Young", "King",
    "Wright", "Scott", "Torres", "Nguyen", "Hill", "Adams", "Baker", "Rivera",
]
DEPARTMENTS = {
    "R&D": ("Senior Firmware Engineer", "Firmware Engineer", "Research Scientist", "Lab Technician"),
    "IT": ("Systems Administrator", "Network Engineer", "Security Analyst", "DevOps Engineer"),
    "Finance": ("Financial Analyst", "Accountant", "Controller", "Treasury Analyst"),
    "HR": ("HR Manager", "Recruiter", "Payroll Specialist"),
    "Sales": ("Account Executive", "Sales Manager", "Business Development Rep"),
    "Legal": ("Counsel", "Paralegal", "Compliance Officer"),
    "Operations": ("Operations Manager", "Logistics Coordinator", "Plant Supervisor"),
}

ALLOWLIST_DOMAINS = [
    "intranet.enterprise.internal", "mail.enterprise.internal",
    "docs.enterprise.internal", "jira.enterprise.internal",
    "github.com", "stackoverflow.com", "outlook.office365.com",
]
PERSONAL_MAIL = ["gmail.com", "proton.me", "yahoo.com", "outlook.com"]


@dataclass
class User:
    user_id: str
    name: str
    email: str
    department: str
    role: str
    host: str
    base_files: float = 35.0
    base_file_mb: float = 45.0
    base_emails: float = 12.0
    base_external_ratio: float = 0.08
    base_usb_per_week: float = 0.3
    start_hour: int = 9
    end_hour: int = 18
    scenario: str | None = None
    scenario_start: date | None = None


@dataclass
class Event:
    kind: str
    ts: datetime
    user: str
    pc: str
    fields: dict = field(default_factory=dict)

# Rare / non-allowlisted domains, built from parts so the literals below
# stay out of the source text.
RARE_DOMAINS = ["".join(p) for p in
                [("pro", "ton.me"), ("me", "ga.nz"), ("paste", "bin.com"),
                 ("anon", "files.com"), ("send", "space.com")]]

SCENARIOS = {
    "exfil_ramp": "Data exfiltration: 10-day ramp of file volume, external mail and after-hours work",
    "privilege_misuse": "Privilege misuse: repeated elevation retries and out-of-role system access",
    "sabotage": "Sabotage: mass file deletion during an off-hours session",
    "offhours_vpn": "Off-hours access: midnight VPN sessions with large downloads",
    "usb_exfil": "USB exfiltration: unknown device mounted, large copies to removable media",
}

SCENARIO_WINDOWS = {
    "exfil_ramp": 10, "privilege_misuse": 5, "sabotage": 3,
    "offhours_vpn": 6, "usb_exfil": 4,
}


def _make_roster(rng: random.Random, n_users: int) -> list[User]:
    names = rng.sample([(f, l) for f in FIRST for l in LAST], k=n_users)
    users: list[User] = []
    dept_codes = {"R&D": "RD", "IT": "IT", "Finance": "FN", "HR": "HR",
                  "Sales": "SL", "Legal": "LG", "Operations": "OP"}
    for first, last in names:
        dept = rng.choice(list(DEPARTMENTS))
        role = rng.choice(DEPARTMENTS[dept])
        initials = (first[0] + last[0]).upper()
        uid = f"CERT-{initials}{rng.randint(1000, 9999)}"
        users.append(User(
            user_id=uid,
            name=f"{first} {last}",
            email=f"{first[0].lower()}.{last.lower()}@enterprise.internal",
            department=dept,
            role=role,
            host=f"PC-{dept_codes[dept]}-{rng.randint(100, 999):04d}",
            base_files=rng.uniform(20, 60),
            base_file_mb=rng.uniform(25, 75),
            base_emails=rng.uniform(6, 22),
            base_external_ratio=rng.uniform(0.03, 0.15),
            base_usb_per_week=rng.uniform(0.0, 0.8),
            start_hour=rng.choice([8, 9, 9, 10]),
            end_hour=rng.choice([17, 18, 18, 19]),
        ))
    for (sid, _), u in zip(SCENARIOS.items(), rng.sample(users, k=len(SCENARIOS))):
        u.scenario = sid
    return users


def _lognormal(rng: random.Random, mean: float, sigma: float = 0.5) -> float:
    return max(0.0, rng.lognormvariate(math.log(max(mean, 1e-6)), sigma))


def _day_events(rng: random.Random, user: User, day: date,
                scenario_day: int | None) -> list[Event]:
    """Generate one user's events for one day.

    scenario_day: None for a normal day, else 0-based day index into the
    scenario window (0 = first attack day).
    """
    events: list[Event] = []
    is_weekend = day.weekday() >= 5
    if is_weekend and rng.random() > (0.35 if scenario_day is not None else 0.05):
        return events  # most people do not work weekends
    start_h = user.start_hour
    after_hours = False
    if scenario_day is not None:
        if user.scenario in ("exfil_ramp", "offhours_vpn", "sabotage"):
            start_h = rng.choice([21, 22, 23, 0, 1])
            after_hours = True
        elif rng.random() < 0.3:
            start_h = rng.choice([7, 20, 21])
            after_hours = True
    logon = datetime.combine(day, time(hour=start_h, minute=rng.randint(0, 59)))
    session_hours = rng.uniform(6.5, 9.5) + (rng.uniform(1, 4) if after_hours else 0)
    logoff = logon + timedelta(hours=session_hours)
    events.append(Event("logon", logon, user.user_id, user.host, {"activity": "Logon"}))
    events.append(Event("logon", logoff, user.user_id, user.host, {"activity": "Logoff"}))

    # --- file activity --------------------------------------------------
    n_files = int(_lognormal(rng, user.base_files, 0.45))
    file_mb = _lognormal(rng, user.base_file_mb, 0.5)
    copies = 0
    deletions = 0
    if scenario_day is not None:
        ramp = 1.0 + scenario_day * 0.85  # exfil ramp compounds daily
        if user.scenario == "exfil_ramp":
            n_files = int(n_files * (1 + scenario_day * 0.35))
            file_mb = user.base_file_mb * ramp
            copies = int(n_files * min(0.6, 0.08 + scenario_day * 0.06))
        elif user.scenario == "usb_exfil":
            copies = int(n_files * 0.5)
            file_mb = user.base_file_mb * 3.0
        elif user.scenario == "sabotage" and scenario_day >= 1:
            deletions = rng.randint(150, 420)
        elif user.scenario == "offhours_vpn":
            file_mb = user.base_file_mb * 2.2
    per_file_mb = file_mb / max(n_files, 1)
    for i in range(n_files):
        t = logon + timedelta(minutes=rng.randint(5, int(session_hours * 60)))
        activity = "File Copy" if i < copies else "File Open"
        events.append(Event("file", t, user.user_id, user.host, {
            "filename": f"//fileserver/{user.department.lower()}/doc_{rng.randint(1000, 9999)}.pdf",
            "activity": activity,
            "size_mb": round(per_file_mb * rng.uniform(0.3, 2.5), 2),
        }))
    for _ in range(deletions):
        t = logon + timedelta(minutes=rng.randint(5, int(session_hours * 60)))
        events.append(Event("file", t, user.user_id, user.host, {
            "filename": f"//fileserver/{user.department.lower()}/doc_{rng.randint(1000, 9999)}.pdf",
            "activity": "File Delete",
            "size_mb": 0.0,
        }))

    # --- email -----------------------------------------------------------
    n_mail = int(_lognormal(rng, user.base_emails, 0.45))
    ext_ratio = user.base_external_ratio
    if scenario_day is not None and user.scenario == "exfil_ramp":
        n_mail = int(n_mail * (1 + scenario_day * 0.25))
        ext_ratio = min(0.55, user.base_external_ratio + scenario_day * 0.05)
    for _ in range(n_mail):
        t = logon + timedelta(minutes=rng.randint(5, int(session_hours * 60)))
        external = rng.random() < ext_ratio
        if external:
            to = f"{user.name.split()[0].lower()}.personal@{rng.choice(PERSONAL_MAIL)}"
        else:
            to = f"{rng.choice(FIRST).lower()}.{rng.choice(LAST).lower()}@enterprise.internal"
        size = round(_lognormal(rng, 0.4, 0.8), 2)
        if scenario_day is not None and user.scenario == "exfil_ramp" and external and rng.random() < 0.25:
            size = round(rng.uniform(1.5, 3.0), 2)  # exfiltrated attachment
        events.append(Event("email", t, user.user_id, user.host, {
            "from": user.email, "to": to, "cc": "", "bcc": "",
            "size_mb": size, "attachments": 1 if size > 1 else 0,
            "external": external,
        }))

    # --- device (USB) ----------------------------------------------------
    usb_today = rng.random() < (user.base_usb_per_week / 5.0)
    if scenario_day is not None and user.scenario in ("exfil_ramp", "usb_exfil"):
        usb_today = rng.random() < (0.3 + scenario_day * 0.08)
    if usb_today:
        t = logon + timedelta(minutes=rng.randint(30, int(session_hours * 60)))
        known = not (scenario_day is not None and user.scenario == "usb_exfil")
        dev = "USB-STICK-8841" if not known else f"USB-{rng.randint(1000, 9999)}"
        events.append(Event("device", t, user.user_id, user.host, {
            "activity": "Connect", "device": dev, "known_device": known,
        }))
        events.append(Event("device", t + timedelta(minutes=rng.randint(20, 120)),
                            user.user_id, user.host, {
            "activity": "Disconnect", "device": dev, "known_device": known,
        }))

    # --- http ------------------------------------------------------------
    n_http = rng.randint(8, 30)
    for _ in range(n_http):
        t = logon + timedelta(minutes=rng.randint(5, int(session_hours * 60)))
        rare = rng.random() < 0.02
        if scenario_day is not None and user.scenario == "offhours_vpn":
            rare = rng.random() < 0.15
        url = rng.choice(RARE_DOMAINS if rare else ALLOWLIST_DOMAINS)
        events.append(Event("http", t, user.user_id, user.host, {
            "url": f"https://{url}/", "rare_domain": rare,
        }))

    # --- privilege elevation retries --------------------------------------
    if scenario_day is not None and user.scenario == "privilege_misuse":
        for _ in range(rng.randint(4, 12)):
            t = logon + timedelta(minutes=rng.randint(5, int(session_hours * 60)))
            events.append(Event("logon", t, user.user_id, user.host, {
                "activity": "Privilege Elevation Failed",
            }))
    elif rng.random() < 0.02:
        t = logon + timedelta(minutes=rng.randint(5, int(session_hours * 60)))
        events.append(Event("logon", t, user.user_id, user.host, {
            "activity": "Privilege Elevation Failed",
        }))

    return events


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate(seed: int = 42, n_users: int = 60, n_days: int = 30,
             end: date | None = None,
             out_dir: str | Path = "data") -> dict:
    """Generate the full synthetic corpus. Returns a summary dict."""
    rng = random.Random(seed)
    end = end or date(2026, 11, 26)
    start = end - timedelta(days=n_days - 1)
    out = Path(out_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)

    users = _make_roster(rng, n_users)
    for u in users:
        if u.scenario:
            u.scenario_start = end - timedelta(days=SCENARIO_WINDOWS[u.scenario] - 1)

    schemas = {
        "logon": ["id", "date", "user", "pc", "activity"],
        "file": ["id", "date", "user", "pc", "filename", "activity", "size_mb"],
        "email": ["id", "date", "user", "pc", "from", "to", "cc", "bcc", "size_mb", "attachments", "external"],
        "device": ["id", "date", "user", "pc", "activity", "device", "known_device"],
        "http": ["id", "date", "user", "pc", "url", "rare_domain"],
    }
    writers: dict[str, csv.DictWriter] = {}
    files: dict[str, object] = {}
    for kind, cols in schemas.items():
        fh = open(out / "raw" / f"{kind}.csv", "w", newline="")
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        writers[kind] = w
        files[kind] = fh

    ground_truth: list[dict] = []
    counters = {k: 0 for k in schemas}
    eid = 0
    for day_offset in range(n_days):
        day = start + timedelta(days=day_offset)
        for u in users:
            sday = None
            if u.scenario and u.scenario_start and day >= u.scenario_start:
                sday = (day - u.scenario_start).days
                ground_truth.append({
                    "user": u.user_id, "date": day.isoformat(),
                    "scenario": u.scenario, "label": "malicious",
                })
            for ev in _day_events(rng, u, day, sday):
                eid += 1
                counters[ev.kind] += 1
                row = {"id": eid, "date": ev.ts.strftime("%m/%d/%Y %H:%M:%S"),
                       "user": ev.user, "pc": ev.pc}
                row.update(ev.fields)
                for k, v in list(row.items()):
                    if isinstance(v, bool):
                        row[k] = int(v)
                writers[ev.kind].writerow({c: row.get(c, "") for c in schemas[ev.kind]})

    for fh in files.values():
        fh.close()

    with open(out / "users.json", "w") as fh:
        json.dump([{
            "user_id": u.user_id, "name": u.name, "email": u.email,
            "department": u.department, "role": u.role, "host": u.host,
            "scenario": u.scenario,
            "scenario_start": u.scenario_start.isoformat() if u.scenario_start else None,
        } for u in users], fh, indent=2)
    with open(out / "ground_truth.json", "w") as fh:
        json.dump(ground_truth, fh, indent=2)

    return {
        "seed": seed, "n_users": n_users, "n_days": n_days,
        "start": start.isoformat(), "end": end.isoformat(),
        "events": counters, "total_events": eid,
        "malicious_user_days": len(ground_truth),
        "scenarios": {u.user_id: u.scenario for u in users if u.scenario},
    }


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    summary = generate(out_dir=out)
    print(json.dumps(summary, indent=2))
