"""RiskSage - streaming: Kafka producer/consumer plus built-in simulator.

Two modes:
  Kafka mode - set RISKSAGE_KAFKA_BOOTSTRAP (e.g. localhost:9092) and run
    `python -m risksage.stream produce` to publish live events to the
    `risksage-events` topic, and `python -m risksage.stream consume` to
    read them back into the API via POST /api/ingest.
  Simulator mode - the default on this machine (no Kafka broker, no Java):
    live_events() yields realistic events forever, with occasional risky
    bursts, so the dashboard's live feed works with zero infrastructure.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.request
from datetime import datetime

TOPIC = "risksage-events"
BOOTSTRAP = os.environ.get("RISKSAGE_KAFKA_BOOTSTRAP", "")
API_URL = os.environ.get("RISKSAGE_API_URL", "http://127.0.0.1:8000")


def _pick(rng: random.Random, users: list[dict]) -> dict:
    return rng.choice(users)


def live_events(users: list[dict], seed: int = 7):
    """Infinite generator of realistic live events (simulator mode)."""
    rng = random.Random(seed)
    kinds = ["logon", "file", "email", "http", "device"]
    while True:
        u = _pick(rng, users)
        kind = rng.choices(kinds, weights=[15, 40, 25, 15, 5])[0]
        now = datetime.now().strftime("%H:%M:%S")
        risky = rng.random() < 0.08
        if kind == "logon":
            ev = {"kind": "logon", "user": u["user_id"], "pc": u["host"],
                  "activity": "Logon", "summary": f"{u['name']} logged on",
                  "risk": "low"}
        elif kind == "file":
            ev = {"kind": "file", "user": u["user_id"], "pc": u["host"],
                  "activity": "File Copy" if risky else "File Open",
                  "summary": (f"{u['name']} copied {rng.randint(20, 120)} files"
                              if risky else f"{u['name']} opened a document"),
                  "risk": "high" if risky else "low"}
        elif kind == "email":
            ev = {"kind": "email", "user": u["user_id"], "pc": u["host"],
                  "activity": "Email Sent",
                  "summary": (f"{u['name']} emailed {rng.uniform(1.5, 3):.1f} MB "
                              "to a personal address" if risky else
                              f"{u['name']} sent an internal email"),
                  "risk": "high" if risky else "low"}
        elif kind == "device":
            ev = {"kind": "device", "user": u["user_id"], "pc": u["host"],
                  "activity": "Connect",
                  "summary": (f"Unknown USB device mounted on {u['host']}"
                              if risky else f"Known USB device connected on {u['host']}"),
                  "risk": "medium" if risky else "low"}
        else:
            ev = {"kind": "http", "user": u["user_id"], "pc": u["host"],
                  "activity": "Web Visit",
                  "summary": f"{u['name']} visited an internal page",
                  "risk": "low"}
        ev["ts"] = now
        yield ev


# ---------------------------------------------------------------------------
# Kafka mode
# ---------------------------------------------------------------------------

def get_producer():
    from kafka import KafkaProducer
    if not BOOTSTRAP:
        raise RuntimeError("RISKSAGE_KAFKA_BOOTSTRAP is not set")
    return KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"))


def produce_forever(users: list[dict]) -> None:
    producer = get_producer()
    print(f"producing to {TOPIC} on {BOOTSTRAP}")
    for ev in live_events(users):
        producer.send(TOPIC, ev)
        time.sleep(2)


def consume_forever() -> None:
    from kafka import KafkaConsumer
    if not BOOTSTRAP:
        raise RuntimeError("RISKSAGE_KAFKA_BOOTSTRAP is not set")
    consumer = KafkaConsumer(
        TOPIC, bootstrap_servers=BOOTSTRAP, auto_offset_reset="latest",
        value_deserializer=lambda b: json.loads(b.decode("utf-8")))
    print(f"consuming {TOPIC} on {BOOTSTRAP}; forwarding to {API_URL}/api/ingest")
    batch: list[dict] = []
    for msg in consumer:
        batch.append(msg.value)
        if len(batch) >= 20:
            _post_batch(batch)
            batch = []
    if batch:
        _post_batch(batch)


def _post_batch(batch: list[dict]) -> None:
    req = urllib.request.Request(
        f"{API_URL}/api/ingest",
        data=json.dumps({"events": batch}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            print("ingested", len(batch), "->", resp.status)
    except Exception as exc:  # noqa: BLE001 - log and keep consuming
        print("ingest failed:", exc)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    mode = sys.argv[1] if len(sys.argv) > 1 else "produce"
    if mode == "consume":
        consume_forever()
    else:
        users = json.loads(Path("data/users.json").read_text())
        produce_forever(users)
