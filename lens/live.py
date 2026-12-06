"""
A live ride: what the lens page streams, turned into a stored ride.

Message protocol (WebSocket /ws/lens):
  text {"type": "start", "fuel": "full", "label": "office"}  -> {"type": "started", "ride_id"}
  text {"type": "samples", "gps": [...], "imu": [...]}      -> {"type": "live", "kmh", ...}
  binary  one JPEG frame
  text {"type": "stop"}                                     -> {"type": "summary", ...}

The newest frame is always written to data/lens/latest.jpg (+ latest.json),
which is how Riya's `look` tool sees through the lens even from another
process (the voice loop).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from .analysis import summarise
from .rides import RideStore

logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 2_000_000


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class LiveRide:
    def __init__(self, store: RideStore, folder: Path, frame_every_s: float = 2.0,
                 max_frames: int = 900, clock=time.time):
        self.store = store
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.frame_every_s = frame_every_s
        self.max_frames = max_frames
        self.clock = clock
        self.ride_id: int | None = None
        self._last_saved = 0.0
        self._saved = 0
        self._last_speed = None

    def handle_text(self, msg: dict) -> dict | None:
        kind = msg.get("type")
        if kind == "start":
            if self.ride_id is not None:
                self.stop()
            self.ride_id = self.store.start(str(msg.get("fuel", "")), str(msg.get("label", "")),
                                            source=str(msg.get("source", "phone")),
                                            at=self.clock())
            self._saved = 0
            logger.info("lens: ride %s started", self.ride_id)
            return {"type": "started", "ride_id": self.ride_id}
        if kind == "samples":
            if self.ride_id is None:
                return {"type": "error", "message": "start a ride first"}
            gps = msg.get("gps") or []
            n_gps = self.store.add_gps(self.ride_id, gps[:500])
            self.store.add_imu(self.ride_id, (msg.get("imu") or [])[:5000])
            if gps and gps[-1].get("speed") is not None:
                try:
                    self._last_speed = float(gps[-1]["speed"]) * 3.6
                except (TypeError, ValueError):
                    pass
            self._write_status()
            return {"type": "live", "gps_points": n_gps,
                    "kmh": round(self._last_speed, 1) if self._last_speed is not None else None}
        if kind == "stop":
            return self.stop()
        return None

    def handle_frame(self, data: bytes) -> None:
        if not data or len(data) > MAX_FRAME_BYTES or data[:2] != b"\xff\xd8":
            return  # not a JPEG
        now = self.clock()
        _atomic_write(self.folder / "latest.jpg", data)
        self._write_status(frame_at=now)
        if (self.ride_id is not None and self._saved < self.max_frames
                and now - self._last_saved >= self.frame_every_s):
            self.store.frame_path(self.ride_id, now).write_bytes(data)
            self._last_saved = now
            self._saved += 1

    def _write_status(self, frame_at: float | None = None) -> None:
        status_path = self.folder / "latest.json"
        try:
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
        except (OSError, json.JSONDecodeError):
            status = {}
        status.update({"ride_id": self.ride_id, "kmh": self._last_speed,
                       "updated_at": self.clock()})
        if frame_at:
            status["frame_at"] = frame_at
        _atomic_write(status_path, json.dumps(status).encode())

    def stop(self) -> dict:
        if self.ride_id is None:
            return {"type": "summary", "ride_id": None, "summary": {"ok": False}}
        rid, self.ride_id = self.ride_id, None
        summary = summarise(self.store.gps(rid), self.store.imu(rid))
        summary["frames"] = self._saved
        self.store.finish(rid, summary, at=self.clock())
        self._write_status()
        logger.info("lens: ride %s finished: %s km", rid, summary.get("distance_km"))
        return {"type": "summary", "ride_id": rid, "summary": summary}


def latest_frame(folder: Path, max_age_s: float = 15.0, clock=time.time):
    """(jpeg bytes, status) if the lens sent a frame recently, else (None, status)."""
    folder = Path(folder)
    try:
        status = json.loads((folder / "latest.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None, {}
    at = status.get("frame_at")
    if not at or clock() - at > max_age_s:
        return None, status
    try:
        return (folder / "latest.jpg").read_bytes(), status
    except OSError:
        return None, status
