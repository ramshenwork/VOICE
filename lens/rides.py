"""
Ride recordings: GPS track, motion sensors and sampled camera frames.

A ride is whatever happens between "start" and "stop" on the lens page. Tagged
with the fuel level and a label, so rides can later be compared ("full tank vs
near empty", "this week vs last week").

Stored in the same local SQLite file as everything else; frames go to
data/lens/<ride id>/ as JPEG. Nothing leaves the machine.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS rides (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  REAL    NOT NULL,
    ended_at    REAL,
    fuel        TEXT    NOT NULL DEFAULT '',     -- empty | low | half | full | ''
    label       TEXT    NOT NULL DEFAULT '',
    source      TEXT    NOT NULL DEFAULT 'phone',
    summary     TEXT    NOT NULL DEFAULT ''      -- JSON, filled when the ride ends
);
CREATE TABLE IF NOT EXISTS ride_gps (
    ride_id     INTEGER NOT NULL,
    t           REAL    NOT NULL,                -- seconds since epoch
    lat         REAL    NOT NULL,
    lon         REAL    NOT NULL,
    speed       REAL,                            -- m/s, from the device if it gives one
    accuracy    REAL,
    heading     REAL
);
CREATE TABLE IF NOT EXISTS ride_imu (
    ride_id     INTEGER NOT NULL,
    t           REAL    NOT NULL,
    ax REAL, ay REAL, az REAL                    -- m/s^2, gravity removed
);
CREATE INDEX IF NOT EXISTS ride_gps_ride ON ride_gps(ride_id, t);
CREATE INDEX IF NOT EXISTS ride_imu_ride ON ride_imu(ride_id, t);
"""

FUEL_LEVELS = ("empty", "low", "half", "full")


class RideStore:
    def __init__(self, db_path: Path, frames_dir: Path, clock=time.time):
        self.db_path = Path(db_path)
        self.frames_dir = Path(frames_dir)
        self.clock = clock
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    # -- writing -------------------------------------------------------------
    def start(self, fuel: str = "", label: str = "", source: str = "phone",
              at: float | None = None) -> int:
        fuel = fuel if fuel in FUEL_LEVELS else ""
        with self._lock, self._connect() as conn:
            cur = conn.execute("INSERT INTO rides (started_at, fuel, label, source) "
                               "VALUES (?,?,?,?)",
                               (at or self.clock(), fuel, label[:80], source[:20]))
            return cur.lastrowid

    def add_gps(self, ride_id: int, points: list[dict]) -> int:
        rows = []
        for p in points:
            try:
                lat, lon = float(p["lat"]), float(p["lon"])
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    continue
                rows.append((ride_id, float(p["t"]), lat, lon, _num(p.get("speed")),
                             _num(p.get("acc")), _num(p.get("heading"))))
            except (KeyError, TypeError, ValueError):
                continue
        with self._lock, self._connect() as conn:
            conn.executemany("INSERT INTO ride_gps VALUES (?,?,?,?,?,?,?)", rows)
        return len(rows)

    def add_imu(self, ride_id: int, samples: list[dict]) -> int:
        rows = []
        for s in samples:
            try:
                rows.append((ride_id, float(s["t"]), float(s["ax"]), float(s["ay"]),
                             float(s["az"])))
            except (KeyError, TypeError, ValueError):
                continue
        with self._lock, self._connect() as conn:
            conn.executemany("INSERT INTO ride_imu VALUES (?,?,?,?,?)", rows)
        return len(rows)

    def frame_path(self, ride_id: int, t: float) -> Path:
        folder = self.frames_dir / str(ride_id)
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{int(t * 1000)}.jpg"

    def finish(self, ride_id: int, summary: dict, at: float | None = None) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE rides SET ended_at = ?, summary = ? WHERE id = ?",
                         (at or self.clock(), json.dumps(summary), ride_id))

    def tag(self, ride_id: int, fuel: str | None = None, label: str | None = None) -> bool:
        sets, args = [], []
        if fuel is not None:
            if fuel not in FUEL_LEVELS:
                return False
            sets.append("fuel = ?")
            args.append(fuel)
        if label is not None:
            sets.append("label = ?")
            args.append(label[:80])
        if not sets:
            return False
        with self._lock, self._connect() as conn:
            n = conn.execute(f"UPDATE rides SET {', '.join(sets)} WHERE id = ?",
                             (*args, ride_id)).rowcount
        return n > 0

    # -- reading -------------------------------------------------------------
    def ride(self, ride_id: int) -> dict | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM rides WHERE id = ?", (ride_id,)).fetchone()
        return _ride(r) if r else None

    def rides(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM rides ORDER BY started_at DESC LIMIT ?",
                                (limit,)).fetchall()
        return [_ride(r) for r in rows]

    def last_ride(self) -> dict | None:
        rides = self.rides(1)
        return rides[0] if rides else None

    def gps(self, ride_id: int) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT t, lat, lon, speed, accuracy, heading FROM ride_gps "
                "WHERE ride_id = ? ORDER BY t", (ride_id,))]

    def imu(self, ride_id: int) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT t, ax, ay, az FROM ride_imu WHERE ride_id = ? ORDER BY t", (ride_id,))]

    def frames(self, ride_id: int) -> list[Path]:
        folder = self.frames_dir / str(ride_id)
        return sorted(folder.glob("*.jpg")) if folder.exists() else []


def _num(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _ride(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["summary"] = json.loads(d["summary"]) if d["summary"] else {}
    return d
