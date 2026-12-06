"""SQLite logging for vehicles, plates, parking sessions, counts, events."""
from __future__ import annotations
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS vehicles(
  track_id INTEGER PRIMARY KEY, class_name TEXT, first_seen REAL, last_seen REAL);
CREATE TABLE IF NOT EXISTS plate_reads(
  id INTEGER PRIMARY KEY AUTOINCREMENT, track_id INTEGER, plate TEXT,
  confidence REAL, uncertain INTEGER, ts REAL);
CREATE TABLE IF NOT EXISTS parking_sessions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, slot_id TEXT, track_id INTEGER,
  plate TEXT, entry_ts REAL, exit_ts REAL, duration_s REAL);
CREATE TABLE IF NOT EXISTS counts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, class_name TEXT,
  direction TEXT, count INTEGER);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, type TEXT, severity TEXT,
  track_id INTEGER, detail TEXT);
CREATE TABLE IF NOT EXISTS signs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, label TEXT, class_id INTEGER,
  confidence REAL, uncertain INTEGER, scene TEXT);
CREATE TABLE IF NOT EXISTS signal_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, state TEXT, score REAL);
CREATE TABLE IF NOT EXISTS queue_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, approach TEXT, waiting INTEGER);
CREATE TABLE IF NOT EXISTS flow_series(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, vehicles INTEGER);
"""


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def upsert_vehicle(self, track_id, class_name, ts):
        self.conn.execute(
            "INSERT INTO vehicles VALUES(?,?,?,?) ON CONFLICT(track_id) DO UPDATE "
            "SET last_seen=excluded.last_seen",
            (track_id, class_name, ts, ts))
        self.conn.commit()

    def add_plate(self, track_id, plate, confidence, uncertain, ts):
        self.conn.execute("INSERT INTO plate_reads(track_id,plate,confidence,uncertain,ts) VALUES(?,?,?,?,?)",
                          (track_id, plate, confidence, int(uncertain), ts))
        self.conn.commit()

    def open_session(self, slot_id, track_id, plate, ts):
        cur = self.conn.execute(
            "INSERT INTO parking_sessions(slot_id,track_id,plate,entry_ts) VALUES(?,?,?,?)",
            (slot_id, track_id, plate, ts))
        self.conn.commit()
        return cur.lastrowid

    def close_session(self, session_id, ts):
        row = self.conn.execute("SELECT entry_ts FROM parking_sessions WHERE id=?", (session_id,)).fetchone()
        if row:
            self.conn.execute("UPDATE parking_sessions SET exit_ts=?, duration_s=? WHERE id=?",
                              (ts, ts - row["entry_ts"], session_id))
            self.conn.commit()

    def add_count(self, ts, class_name, direction, count=1):
        self.conn.execute("INSERT INTO counts(ts,class_name,direction,count) VALUES(?,?,?,?)",
                          (ts, class_name, direction, count))
        self.conn.commit()

    def add_event(self, ts, type_, severity, track_id, detail):
        self.conn.execute("INSERT INTO events(ts,type,severity,track_id,detail) VALUES(?,?,?,?,?)",
                          (ts, type_, severity, track_id, detail))
        self.conn.commit()

    def add_flow(self, ts, vehicles):
        self.conn.execute("INSERT INTO flow_series(ts,vehicles) VALUES(?,?)", (ts, vehicles))
        self.conn.commit()

    # -- queries used by the dashboard -------------------------------------
    def search_plates(self, query=""):
        rows = self.conn.execute(
            "SELECT * FROM plate_reads WHERE plate LIKE ? ORDER BY ts DESC LIMIT 200",
            (f"%{query.upper()}%",)).fetchall()
        return [dict(r) for r in rows]

    def recent_events(self, limit=100):
        rows = self.conn.execute("SELECT * FROM events ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def count_totals(self):
        rows = self.conn.execute(
            "SELECT class_name, direction, SUM(count) AS n FROM counts GROUP BY class_name, direction").fetchall()
        return [dict(r) for r in rows]

    def flow(self):
        rows = self.conn.execute("SELECT ts, vehicles FROM flow_series ORDER BY ts").fetchall()
        return [dict(r) for r in rows]

    def sessions(self):
        rows = self.conn.execute("SELECT * FROM parking_sessions ORDER BY entry_ts DESC LIMIT 200").fetchall()
        return [dict(r) for r in rows]

    def add_sign(self, ts, label, class_id, confidence, uncertain, scene=""):
        self.conn.execute("INSERT INTO signs(ts,label,class_id,confidence,uncertain,scene) VALUES(?,?,?,?,?,?)",
                          (ts, label, class_id, confidence, int(uncertain), scene))
        self.conn.commit()

    def signs(self, query=""):
        rows = self.conn.execute(
            "SELECT * FROM signs WHERE label LIKE ? ORDER BY ts DESC LIMIT 200",
            (f"%{query}%",)).fetchall()
        return [dict(r) for r in rows]

    def log_signal(self, ts, state, score=0.0):
        self.conn.execute("INSERT INTO signal_log(ts,state,score) VALUES(?,?,?)", (ts, state, score))
        self.conn.commit()

    def latest_signal(self):
        row = self.conn.execute("SELECT * FROM signal_log ORDER BY ts DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def log_queue(self, ts, approach, waiting):
        self.conn.execute("INSERT INTO queue_log(ts,approach,waiting) VALUES(?,?,?)", (ts, approach, waiting))
        self.conn.commit()

    def latest_queues(self):
        rows = self.conn.execute(
            "SELECT approach, waiting FROM queue_log WHERE (approach, ts) IN "
            "(SELECT approach, MAX(ts) FROM queue_log GROUP BY approach)").fetchall()
        return {r["approach"]: r["waiting"] for r in rows}

    def close(self):
        self.conn.close()
