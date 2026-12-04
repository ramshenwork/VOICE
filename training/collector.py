"""
Collecting fine-tuning data from real conversations.

After every reply the collector stores exactly what the model saw (system
prompt, recent conversation, tool calls and their results) and what it said.
The next thing you say, if it comes within a few minutes, scores that reply:

    "nope, not like that"   -> corrected (bad example)
    "perfect, thanks"       -> good example
    carrying on normally    -> neutral

`training.export` then turns this into:
    train.jsonl / valid.jsonl   good replies, for supervised fine-tuning (SFT)
    preferences.jsonl           corrected reply vs the reply that fixed it (DPO)

The format is OpenAI chat format, which both OpenAI fine-tuning and local
tools (mlx-lm, Unsloth, axolotl) accept.

Everything stays in the local SQLite file. Nothing is exported until you run
the export command, and the export scrubs secrets.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import zlib
from pathlib import Path

from insights.engine import CORRECTION, FOLLOW_UP_S, InsightEngine

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS train_prompts (
    hash        TEXT PRIMARY KEY,
    body        BLOB NOT NULL            -- zlib-compressed text
);
CREATE TABLE IF NOT EXISTS exchanges (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL    NOT NULL,
    session     TEXT    NOT NULL DEFAULT '',
    user_text   TEXT    NOT NULL,
    reply       TEXT    NOT NULL,
    tools_used  TEXT    NOT NULL DEFAULT '',
    system_hash TEXT    NOT NULL,
    tools_hash  TEXT    NOT NULL,
    messages    BLOB    NOT NULL,        -- zlib JSON, OpenAI chat format
    feedback    REAL,                    -- -1..1 from the next utterance
    corrected   INTEGER NOT NULL DEFAULT 0,
    fixed_by    INTEGER,                 -- id of the exchange that fixed it
    error       TEXT    NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS exchanges_ts ON exchanges(ts);
"""


def _pack(obj) -> bytes:
    data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return zlib.compress(data.encode())


def _unpack(blob: bytes, as_json: bool = True):
    text = zlib.decompress(blob).decode()
    return json.loads(text) if as_json else text


class TrainingCollector:
    def __init__(self, db_path: Path, clock=time.time):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _store_blob(self, conn, body) -> str:
        text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False,
                                                             sort_keys=True)
        h = hashlib.sha256(text.encode()).hexdigest()[:24]
        conn.execute("INSERT OR IGNORE INTO train_prompts (hash, body) VALUES (?, ?)",
                     (h, _pack(text)))
        return h

    def record(self, trace: dict, user_text: str, reply, session: str = "") -> None:
        """Never raises: data collection must not break a reply."""
        try:
            self._record(trace, user_text, reply, session)
        except Exception:
            logger.exception("could not record training exchange")

    def _record(self, trace: dict, user_text: str, reply, session: str) -> None:
        now = self.clock()
        text = getattr(reply, "text", "") or ""
        with self._lock, self._connect() as conn:
            prev = conn.execute(
                "SELECT id, ts FROM exchanges WHERE session = ? ORDER BY id DESC LIMIT 1",
                (session,)).fetchone()
            sys_h = self._store_blob(conn, trace.get("system", ""))
            tools_h = self._store_blob(conn, trace.get("tools", []))
            cur = conn.execute(
                "INSERT INTO exchanges (ts, session, user_text, reply, tools_used, system_hash, "
                "tools_hash, messages, error) VALUES (?,?,?,?,?,?,?,?,?)",
                (now, session, user_text, text, ",".join(getattr(reply, "tools_used", []) or []),
                 sys_h, tools_h, _pack(trace.get("messages", [])),
                 getattr(reply, "error", "") or ""))
            new_id = cur.lastrowid
            if prev and now - prev["ts"] <= FOLLOW_UP_S:
                score = InsightEngine._feedback(user_text, 0.0)
                corrected = 1 if CORRECTION.search(user_text or "") else 0
                conn.execute("UPDATE exchanges SET feedback = ?, corrected = ? "
                             "WHERE id = ? AND feedback IS NULL",
                             (score, corrected, prev["id"]))
                if corrected:
                    conn.execute("UPDATE exchanges SET fixed_by = ? WHERE id = ?",
                                 (new_id, prev["id"]))

    # -- reading -----------------------------------------------------------
    def rows(self) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM exchanges ORDER BY id")]

    def blob(self, h: str, as_json: bool = True):
        with self._connect() as conn:
            row = conn.execute("SELECT body FROM train_prompts WHERE hash = ?", (h,)).fetchone()
        if row is None:
            return [] if as_json else ""
        return _unpack(row["body"], as_json)

    @staticmethod
    def messages(row: dict) -> list[dict]:
        return _unpack(row["messages"])

    def stats(self) -> dict:
        rows = self.rows()
        rated = [r for r in rows if r["feedback"] is not None]
        return {
            "exchanges": len(rows),
            "rated": len(rated),
            "liked": sum(1 for r in rated if r["feedback"] > 0.2),
            "corrected": sum(1 for r in rows if r["corrected"]),
            "with_tools": sum(1 for r in rows if r["tools_used"]),
            "errors": sum(1 for r in rows if r["error"]),
            "first": rows[0]["ts"] if rows else None,
            "last": rows[-1]["ts"] if rows else None,
        }

    def forget(self) -> int:
        with self._lock, self._connect() as conn:
            n = conn.execute("DELETE FROM exchanges").rowcount
            conn.execute("DELETE FROM train_prompts")
        return n
