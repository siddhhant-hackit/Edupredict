"""SQLite persistence for cohort snapshots, encrypted temp credentials, interventions, alert rules, and settings."""
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import pandas as pd
from werkzeug.security import check_password_hash, generate_password_hash

DB_PATH = os.environ.get("EDUPREDICT_DB", os.path.join("data", "edupredict.db"))
DEFAULT_THRESHOLDS = {"low_max": 30.0, "med_max": 60.0}
DEFAULT_ALERTS = [
    {"name": "Critical Fail Risk", "feature": "risk_pct", "op": ">=", "threshold": 70.0, "severity": "High"},
    {"name": "Low Attendance Warning", "feature": "attendance", "op": "<", "threshold": 70.0, "severity": "Medium"},
]


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _gen_password(length=8):
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789"
    return "".join(secrets.choice(alphabet) for _ in range(length))


def _cred_key(db_path=None):
    base_dir = os.path.dirname(db_path or DB_PATH) or "."
    os.makedirs(base_dir, exist_ok=True)
    key_path = os.path.join(base_dir, "cred.key")
    if not os.path.exists(key_path):
        with open(key_path, "wb") as f:
            f.write(secrets.token_bytes(32))
    with open(key_path, "rb") as f:
        return f.read()


def _keystream(key, nonce, length):
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def _encrypt_temp(plain, db_path=None):
    if plain is None:
        return None
    key = _cred_key(db_path)
    nonce = secrets.token_bytes(16)
    pt = plain.encode("utf-8")
    ks = _keystream(key, nonce, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    tag = hmac.new(key, nonce + ct, "sha256").digest()[:16]
    return "enc1:" + base64.urlsafe_b64encode(nonce + tag + ct).decode("ascii")


def _decrypt_temp(stored, db_path=None):
    if not stored:
        return None
    if not str(stored).startswith("enc1:"):
        return str(stored)
    try:
        raw = base64.urlsafe_b64decode(stored[5:].encode("ascii"))
        nonce, tag, ct = raw[:16], raw[16:32], raw[32:]
        key = _cred_key(db_path)
        expected = hmac.new(key, nonce + ct, "sha256").digest()[:16]
        if not hmac.compare_digest(tag, expected):
            return None
        ks = _keystream(key, nonce, len(ct))
        return bytes(a ^ b for a, b in zip(ct, ks)).decode("utf-8")
    except Exception:
        return None


@contextmanager
def connect(db_path=None):
    path = db_path or DB_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=None):
    path = db_path or DB_PATH
    with connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                features_json TEXT
            );
            CREATE TABLE IF NOT EXISTS student_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                snapshot_id INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
                student_id TEXT NOT NULL,
                batch TEXT NOT NULL,
                risk_pct REAL NOT NULL,
                risk_level TEXT NOT NULL,
                pc1 REAL NOT NULL,
                pc2 REAL NOT NULL,
                data_json TEXT NOT NULL,
                UNIQUE(snapshot_id, student_id)
            );
            CREATE INDEX IF NOT EXISTS idx_records_sid ON student_records(student_id);
            CREATE TABLE IF NOT EXISTS student_credentials (
                student_id TEXT PRIMARY KEY,
                pw_hash TEXT NOT NULL,
                temp_pw TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                category TEXT NOT NULL,
                action_plan TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Planned',
                notes TEXT NOT NULL DEFAULT '',
                risk_at_start REAL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alert_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                feature TEXT NOT NULL,
                op TEXT NOT NULL,
                threshold REAL NOT NULL,
                severity TEXT NOT NULL DEFAULT 'High',
                enabled INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            """
        )
        # Migrate older schemas gracefully
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(snapshots)").fetchall()}
        if "features_json" not in cols:
            conn.execute("ALTER TABLE snapshots ADD COLUMN features_json TEXT")

        # Encrypt any legacy plaintext temp_pw entries
        legacy = conn.execute(
            "SELECT student_id, temp_pw FROM student_credentials WHERE temp_pw IS NOT NULL AND temp_pw NOT LIKE 'enc1:%'"
        ).fetchall()
        for row in legacy:
            conn.execute(
                "UPDATE student_credentials SET temp_pw=? WHERE student_id=?",
                (_encrypt_temp(row["temp_pw"], path), row["student_id"]),
            )

        if conn.execute("SELECT COUNT(*) FROM alert_rules").fetchone()[0] == 0:
            for r in DEFAULT_ALERTS:
                conn.execute(
                    "INSERT INTO alert_rules(name, feature, op, threshold, severity, enabled) VALUES(?,?,?,?,?,1)",
                    (r["name"], r["feature"], r["op"], r["threshold"], r["severity"]),
                )
        if conn.execute("SELECT COUNT(*) FROM settings WHERE key='risk_thresholds'").fetchone()[0] == 0:
            conn.execute(
                "INSERT INTO settings(key, value_json) VALUES('risk_thresholds', ?)",
                (json.dumps(DEFAULT_THRESHOLDS),),
            )
        if conn.execute("SELECT COUNT(*) FROM settings WHERE key='batch_aliases'").fetchone()[0] == 0:
            conn.execute("INSERT INTO settings(key, value_json) VALUES('batch_aliases', '{}')")


# ---------- settings ----------
def get_setting(key, default=None, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row["value_json"]) if row else default


def set_setting(key, value, db_path=None):
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO settings(key, value_json) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
            (key, json.dumps(value)),
        )


# ---------- credentials ----------
def ensure_student_credentials(student_ids, db_path=None):
    path = db_path or DB_PATH
    now = _now()
    with connect(path) as conn:
        existing = {r["student_id"] for r in conn.execute("SELECT student_id FROM student_credentials")}
        batch_rows = []
        for sid in student_ids:
            sid = str(sid).strip()
            if sid and sid not in existing:
                pw = _gen_password(8)
                batch_rows.append(
                    (
                        sid,
                        generate_password_hash(pw, method="pbkdf2:sha256"),
                        _encrypt_temp(pw, path),
                        now,
                    )
                )
                existing.add(sid)
        if batch_rows:
            conn.executemany(
                "INSERT INTO student_credentials(student_id, pw_hash, temp_pw, updated_at) VALUES(?,?,?,?)",
                batch_rows,
            )


def verify_student_password(student_id, password, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT pw_hash FROM student_credentials WHERE student_id=?", (str(student_id).strip(),)
        ).fetchone()
        return bool(row and check_password_hash(row["pw_hash"], password))


def reset_student_password(student_id, db_path=None):
    path = db_path or DB_PATH
    pw = _gen_password(8)
    now = _now()
    with connect(path) as conn:
        conn.execute(
            """INSERT INTO student_credentials(student_id, pw_hash, temp_pw, updated_at)
               VALUES(?,?,?,?) ON CONFLICT(student_id)
               DO UPDATE SET pw_hash=excluded.pw_hash, temp_pw=excluded.temp_pw, updated_at=excluded.updated_at""",
            (
                str(student_id).strip(),
                generate_password_hash(pw, method="pbkdf2:sha256"),
                _encrypt_temp(pw, path),
                now,
            ),
        )
    return pw


def change_student_password(student_id, new_password, db_path=None):
    if len(new_password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE student_credentials SET pw_hash=?, temp_pw=NULL, updated_at=? WHERE student_id=?",
            (generate_password_hash(new_password), _now(), str(student_id).strip()),
        )


def get_student_logins(student_ids, db_path=None):
    path = db_path or DB_PATH
    ensure_student_credentials(student_ids, db_path=path)
    with connect(path) as conn:
        rows = {
            r["student_id"]: _decrypt_temp(r["temp_pw"], path)
            for r in conn.execute("SELECT student_id, temp_pw FROM student_credentials")
        }
    return [
        {"student_id": sid, "password": rows.get(sid) or "(changed by student — use Reset to issue new)"}
        for sid in student_ids
    ]


# ---------- snapshots & longitudinal records ----------
def _clean_id(v):
    try:
        if float(v).is_integer():
            return str(int(float(v)))
    except (TypeError, ValueError):
        pass
    return str(v).strip()


def save_snapshot(name, df, idcol=None, set_active=True, features=None, db_path=None):
    path = db_path or DB_PATH
    name = (name or "").strip() or f"Cohort {_now()}"
    df = df.copy()
    if "_id" not in df.columns:
        df["_id"] = df[idcol].map(_clean_id) if idcol and idcol in df.columns else [str(i) for i in range(1, len(df) + 1)]
    df["_id"] = df["_id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["_id"], keep="last").reset_index(drop=True)

    feat_json = json.dumps(list(features)) if features is not None else None
    now = _now()
    with connect(path) as conn:
        existing = conn.execute("SELECT id, features_json FROM snapshots WHERE name=?", (name,)).fetchone()
        if existing:
            sid = existing["id"]
            conn.execute("DELETE FROM student_records WHERE snapshot_id=?", (sid,))
            conn.execute(
                "UPDATE snapshots SET created_at=?, row_count=?, features_json=COALESCE(?, features_json) WHERE id=?",
                (now, len(df), feat_json, sid),
            )
        else:
            cur = conn.execute(
                "INSERT INTO snapshots(name, created_at, row_count, is_active, features_json) VALUES(?,?,?,0,?)",
                (name, now, len(df), feat_json),
            )
            sid = cur.lastrowid

        if set_active:
            conn.execute("UPDATE snapshots SET is_active=0")
            conn.execute("UPDATE snapshots SET is_active=1 WHERE id=?", (sid,))

        records = df.to_dict(orient="records")
        row_tuples = []
        for rec in records:
            clean_rec = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in rec.items()}
            row_tuples.append(
                (
                    sid,
                    str(clean_rec["_id"]),
                    str(clean_rec["batch"]),
                    float(clean_rec["risk_pct"]),
                    str(clean_rec["risk_level"]),
                    float(clean_rec.get("pc1", 0.0)),
                    float(clean_rec.get("pc2", 0.0)),
                    json.dumps(clean_rec),
                )
            )
        conn.executemany(
            """INSERT INTO student_records(snapshot_id, student_id, batch, risk_pct, risk_level, pc1, pc2, data_json)
               VALUES(?,?,?,?,?,?,?,?)""",
            row_tuples,
        )
    ensure_student_credentials(df["_id"].tolist(), db_path=path)
    return sid


def list_snapshots(db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, name, created_at, row_count, is_active, features_json FROM snapshots ORDER BY id ASC"
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        fj = d.pop("features_json", None)
        d["features"] = json.loads(fj) if fj else None
        out.append(d)
    return out


def get_snapshot_meta(snapshot_id, db_path=None):
    with connect(db_path) as conn:
        r = conn.execute(
            "SELECT id, name, created_at, row_count, is_active, features_json FROM snapshots WHERE id=?",
            (int(snapshot_id),),
        ).fetchone()
    if not r:
        return None
    d = dict(r)
    fj = d.pop("features_json", None)
    d["features"] = json.loads(fj) if fj else None
    return d


def set_active_snapshot(snapshot_id, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT id FROM snapshots WHERE id=?", (int(snapshot_id),)).fetchone()
        if not row:
            raise ValueError("Snapshot not found.")
        conn.execute("UPDATE snapshots SET is_active=0")
        conn.execute("UPDATE snapshots SET is_active=1 WHERE id=?", (int(snapshot_id),))


def delete_snapshot(snapshot_id, db_path=None):
    with connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        if count <= 1:
            raise ValueError("Cannot delete the only remaining cohort snapshot.")
        was_active = conn.execute("SELECT is_active FROM snapshots WHERE id=?", (int(snapshot_id),)).fetchone()
        conn.execute("DELETE FROM snapshots WHERE id=?", (int(snapshot_id),))
        if was_active and was_active["is_active"]:
            latest = conn.execute("SELECT id FROM snapshots ORDER BY id DESC LIMIT 1").fetchone()
            if latest:
                conn.execute("UPDATE snapshots SET is_active=1 WHERE id=?", (latest["id"],))


def get_snapshot_df(snapshot_id, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT data_json FROM student_records WHERE snapshot_id=? ORDER BY id ASC",
            (int(snapshot_id),),
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([json.loads(r["data_json"]) for r in rows])


def get_active_snapshot(db_path=None):
    with connect(db_path) as conn:
        snap = conn.execute("SELECT * FROM snapshots WHERE is_active=1 LIMIT 1").fetchone()
        if not snap:
            snap = conn.execute("SELECT * FROM snapshots ORDER BY id DESC LIMIT 1").fetchone()
        if not snap:
            return None, pd.DataFrame()
        snap_dict = dict(snap)
    fj = snap_dict.pop("features_json", None)
    snap_dict["features"] = json.loads(fj) if fj else None
    return snap_dict, get_snapshot_df(snap_dict["id"], db_path=db_path)


def get_previous_snapshot_map(active_snapshot_id, db_path=None):
    with connect(db_path) as conn:
        prev = conn.execute(
            "SELECT id, name FROM snapshots WHERE id < ? ORDER BY id DESC LIMIT 1",
            (int(active_snapshot_id),),
        ).fetchone()
        if not prev:
            return None, {}
        rows = conn.execute(
            "SELECT student_id, batch, risk_pct, risk_level FROM student_records WHERE snapshot_id=?",
            (prev["id"],),
        ).fetchall()
    return dict(prev), {r["student_id"]: dict(r) for r in rows}


def get_student_history(student_id, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            """SELECT s.id AS snapshot_id, s.name AS snapshot_name, s.created_at, s.is_active,
                      r.batch, r.risk_pct, r.risk_level, r.data_json
               FROM student_records r
               JOIN snapshots s ON s.id = r.snapshot_id
               WHERE r.student_id = ?
               ORDER BY s.id ASC""",
            (str(student_id),),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["data"] = json.loads(d.pop("data_json"))
        out.append(d)
    return out


# ---------- interventions ----------
def list_interventions(student_id=None, db_path=None):
    with connect(db_path) as conn:
        if student_id is not None:
            rows = conn.execute(
                "SELECT * FROM interventions WHERE student_id=? ORDER BY id DESC", (str(student_id),)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM interventions ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def add_intervention(student_id, category, action_plan, notes="", risk_at_start=None, status="Planned", db_path=None):
    now = _now()
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO interventions(student_id, category, action_plan, status, notes, risk_at_start, created_at, updated_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (str(student_id), category, action_plan, status, notes, risk_at_start, now, now),
        )
        row = conn.execute("SELECT * FROM interventions WHERE id=?", (cur.lastrowid,)).fetchone()
        return dict(row)


def update_intervention(iid, status=None, notes=None, db_path=None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM interventions WHERE id=?", (int(iid),)).fetchone()
        if not row:
            raise ValueError("Intervention not found.")
        new_status = status if status is not None else row["status"]
        new_notes = notes if notes is not None else row["notes"]
        conn.execute(
            "UPDATE interventions SET status=?, notes=?, updated_at=? WHERE id=?",
            (new_status, new_notes, _now(), int(iid)),
        )
        return dict(conn.execute("SELECT * FROM interventions WHERE id=?", (int(iid),)).fetchone())


def delete_intervention(iid, db_path=None):
    with connect(db_path) as conn:
        conn.execute("DELETE FROM interventions WHERE id=?", (int(iid),))


# ---------- alert rules ----------
def list_alert_rules(db_path=None):
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM alert_rules ORDER BY id ASC").fetchall()]


def add_alert_rule(name, feature, op, threshold, severity="High", db_path=None):
    if op not in (">", ">=", "<", "<="):
        raise ValueError("Invalid comparison operator.")
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO alert_rules(name, feature, op, threshold, severity, enabled) VALUES(?,?,?,?,?,1)",
            (name.strip(), feature.strip(), op, float(threshold), severity),
        )
        return dict(conn.execute("SELECT * FROM alert_rules WHERE id=?", (cur.lastrowid,)).fetchone())


def toggle_alert_rule(rid, db_path=None):
    with connect(db_path) as conn:
        conn.execute("UPDATE alert_rules SET enabled = 1 - enabled WHERE id=?", (int(rid),))


def delete_alert_rule(rid, db_path=None):
    with connect(db_path) as conn:
        conn.execute("DELETE FROM alert_rules WHERE id=?", (int(rid),))
