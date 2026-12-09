"""SQLite storage: one row per measurement run (raw curves + features + labels)."""
import json
import sqlite3
import time

import pandas as pd

from common import extract_features

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT UNIQUE,
    ts REAL,
    device TEXT,
    subject TEXT,
    day TEXT,
    label TEXT,
    meta TEXT,
    curves TEXT,
    features TEXT
)
"""


def connect(path="enose.db"):
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    return conn


def _free_run_id(conn, run_id, curves_json):
    """Same id + same curves = the same run sent twice (safe to replace).
    Same id + different curves = a different run that collided: keep both, never overwrite data."""
    n, cand = 1, run_id
    while True:
        row = conn.execute("SELECT curves FROM runs WHERE run_id=?", (cand,)).fetchone()
        if row is None or row[0] == curves_json:
            return cand
        n += 1
        cand = f"{run_id}-dup{n}"


def save_run(conn, payload):
    """payload: dict published on enose/<id>/run (see README for the format)."""
    curves_json = json.dumps(payload["curves"])
    run_id = _free_run_id(conn, payload["run_id"], curves_json)
    feats = extract_features(
        payload["curves"], payload["temp"], payload["rh_base"], payload["rh_peak"]
    )
    meta = {k: payload[k] for k in ("temp", "rh_base", "rh_peak") if k in payload}
    meta.update(payload.get("meta", {}))
    conn.execute(
        "INSERT OR REPLACE INTO runs (run_id, ts, device, subject, day, label, meta, curves, features)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            payload.get("ts", time.time()),
            payload.get("device", "unknown"),
            payload.get("subject", "unknown"),
            payload["day"] if payload.get("day") not in (None, "", "unknown") else time.strftime("%Y-%m-%d"),
            payload.get("label", "unlabeled"),
            json.dumps(meta),
            curves_json,
            json.dumps(feats),
        ),
    )
    conn.commit()


def load_runs(conn):
    """Returns a DataFrame: metadata columns + one column per feature."""
    df = pd.read_sql_query(
        "SELECT run_id, ts, device, subject, day, label, meta, features FROM runs ORDER BY ts", conn
    )
    if df.empty:
        return df
    feats = pd.DataFrame([json.loads(f) for f in df["features"]])
    meta = pd.DataFrame([json.loads(m) if m else {} for m in df["meta"]])
    for col in ("breath_ok", "confounder", "hours_fasted", "clock", "events", "note"):     # optional run information
        df[col] = meta[col] if col in meta else None
    return pd.concat([df.drop(columns=["features", "meta"]), feats], axis=1)


def load_curves(conn, run_id):
    row = conn.execute("SELECT curves FROM runs WHERE run_id=?", (run_id,)).fetchone()
    return json.loads(row[0]) if row else None


def backup(path, keep=5):
    """Copy the database next to itself in backups/ (timestamped). Keeps the newest `keep` copies. Returns the path."""
    import os
    import shutil
    import time
    if not os.path.exists(path):
        return None
    folder = os.path.join(os.path.dirname(os.path.abspath(path)), "backups")
    os.makedirs(folder, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    dest = os.path.join(folder, f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}.db")
    n = 1
    while os.path.exists(dest):                         # two backups within one second
        dest = os.path.join(folder, f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}-{n}.db")
        n += 1
    shutil.copy2(path, dest)
    old = sorted(f for f in os.listdir(folder) if f.startswith(stem + "-"))
    for f in old[:-keep]:
        os.remove(os.path.join(folder, f))
    return dest
