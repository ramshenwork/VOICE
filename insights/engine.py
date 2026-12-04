"""
The loop: Riya hears you -> this records how and what -> patterns are learned
-> the findings go back into her prompt -> the way you react to her reply is
recorded as feedback -> repeat.

    engine.observe_voice(audio, sr, transcription)   # from the mic, optional
    engine.record(user_text, reply)                  # after every reply
    engine.prompt_block()                            # into the system prompt

Stored in the same local SQLite file as everything else. Only derived data
is kept (topic, a few keywords, mood numbers, prosody numbers), never audio.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .mood import label, text_mood, voice_features
from .patterns import RoutineModel, _mean, _name, _std, all_insights
from .topics import keywords, topic_of

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL    NOT NULL,
    day         TEXT    NOT NULL,
    hour        INTEGER NOT NULL,
    weekday     INTEGER NOT NULL,
    topic       TEXT    NOT NULL,
    tools       TEXT    NOT NULL DEFAULT '',
    keywords    TEXT    NOT NULL DEFAULT '',
    words       INTEGER NOT NULL DEFAULT 0,
    language    TEXT    NOT NULL DEFAULT '',
    valence     REAL    NOT NULL DEFAULT 0,
    energy      REAL    NOT NULL DEFAULT 0,
    stress      REAL    NOT NULL DEFAULT 0,
    mood        TEXT    NOT NULL DEFAULT 'neutral',
    voice       TEXT    NOT NULL DEFAULT '',
    reply_words INTEGER NOT NULL DEFAULT 0,
    feedback    REAL
);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE TABLE IF NOT EXISTS insights (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  REAL    NOT NULL,
    kind        TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    strength    REAL    NOT NULL
);
"""

CORRECTION = re.compile(
    r"^\W*(no\b|nope|wrong|that'?s not|not what i|i said|i asked|you didn'?t|listen|"
    r"too long|shorter|stop|what\?|huh|not like that|almost there|see previous|try again|"
    r"redo)|\b(too long|not what i (asked|meant)|you'?re wrong|that'?s wrong|not helpful|"
    r"useless|not like that|that'?s not it|see previous)\b", re.IGNORECASE)
PRAISE = re.compile(r"\b(thanks|thank you|perfect|great|nice|exactly|love it|awesome|"
                    r"good job|well done|that helps|helpful|shukriya|mast)\b", re.IGNORECASE)

TONE = {
    "stressed": "Be calm and brief. One thing at a time. Don't add tasks; offer to take one "
                "off their plate.",
    "tired": "Keep it short and soft. No big plans or long lists; suggest rest if it fits.",
    "low": "Be warm and gentle, no forced cheer. Joke only if they do first.",
    "frustrated": "Be direct and practical, no jokes. Fix the thing fast.",
    "upbeat": "Match their energy, be playful.",
}

FOLLOW_UP_S = 180       # a reply's "feedback" is the next thing said within 3 min
CURRENT_WINDOW_S = 1200  # "right now" = the last 20 minutes
BASELINE_MIN = 8         # voice samples needed before "quieter than usual" means anything


class InsightEngine:
    def __init__(self, db_path: Path, timezone: str = "Asia/Kolkata",
                 refresh_every: int = 5, clock=time.time):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.tz = ZoneInfo(timezone)
        except Exception:
            self.tz = None
        self.refresh_every = refresh_every
        self.clock = clock
        self._lock = threading.Lock()
        self._pending_voice: tuple[float, dict, str] | None = None
        self._since_refresh = 10 ** 6
        self._cached: list[dict] = []
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _local(self, ts: float) -> datetime:
        return datetime.fromtimestamp(ts, self.tz) if self.tz else datetime.fromtimestamp(ts)

    # -- input -------------------------------------------------------------
    def observe_voice(self, audio, sample_rate: int, transcription) -> None:
        """Called with the audio of an utterance we're about to answer."""
        try:
            words = len((getattr(transcription, "text", "") or "").split())
            feats = voice_features(audio, sample_rate, words)
            lang = getattr(transcription, "language", "") or ""
            self._pending_voice = (self.clock(), feats.as_dict() if feats else {}, lang)
        except Exception:
            logger.exception("voice features failed")

    def record(self, user_text: str, reply=None) -> None:
        """One event per answered utterance. Never raises."""
        try:
            self._record(user_text, reply)
        except Exception:
            logger.exception("could not record insight event")

    def _record(self, user_text: str, reply) -> None:
        now = self.clock()
        voice, lang = {}, ""
        if self._pending_voice and now - self._pending_voice[0] < 60:
            _, voice, lang = self._pending_voice
        self._pending_voice = None
        tools = list(getattr(reply, "tools_used", []) or [])
        mood = text_mood(user_text)
        local = self._local(now)
        reply_words = len((getattr(reply, "text", "") or "").split())
        with self._lock, self._connect() as conn:
            prev = conn.execute("SELECT id, ts, valence FROM events ORDER BY ts DESC LIMIT 1"
                                ).fetchone()
            if prev and now - prev["ts"] <= FOLLOW_UP_S:
                conn.execute("UPDATE events SET feedback = ? WHERE id = ? AND feedback IS NULL",
                             (self._feedback(user_text, mood.valence - prev["valence"]),
                              prev["id"]))
            conn.execute(
                "INSERT INTO events (ts, day, hour, weekday, topic, tools, keywords, words, "
                "language, valence, energy, stress, mood, voice, reply_words) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (now, local.strftime("%Y-%m-%d"), local.hour, local.weekday(),
                 topic_of(user_text, tools), ",".join(tools), ",".join(keywords(user_text)),
                 len(user_text.split()), lang, mood.valence, mood.energy, mood.stress,
                 label(mood.valence, mood.energy, mood.stress),
                 json.dumps(voice) if voice else "", reply_words))
        self._since_refresh += 1

    @staticmethod
    def _feedback(text: str, valence_change: float) -> float:
        score = 0.0
        if CORRECTION.search(text or ""):
            score -= 1.0
        if PRAISE.search(text or ""):
            score += 1.0
        score += max(-0.5, min(0.5, valence_change * 0.5))
        return max(-1.0, min(1.0, score))

    # -- reading -----------------------------------------------------------
    def events(self, days: int = 60) -> list[dict]:
        cutoff = self.clock() - days * 86400
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM events WHERE ts >= ? ORDER BY ts", (cutoff,))
            return [dict(r) for r in rows]

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def forget(self) -> int:
        with self._lock, self._connect() as conn:
            n = conn.execute("DELETE FROM events").rowcount
            conn.execute("DELETE FROM insights")
        self._cached = []
        return n

    def current_state(self) -> dict | None:
        """How they seem in the last 20 minutes, fusing words and voice."""
        now = self.clock()
        evs = self.events(days=30)
        recent = [e for e in evs if now - e["ts"] <= CURRENT_WINDOW_S]
        if not recent:
            return None
        # 5-minute half-life; plain neutral lines ("how have I been?") count for
        # little, so they don't wash out a clear "I'm so stressed" a minute ago.
        weights = [0.5 ** ((now - e["ts"]) / 300) *
                   (1.0 if (abs(e["valence"]) + abs(e["energy"]) + e["stress"]) > 0.05
                    or e["voice"] else 0.15) for e in recent]
        wsum = sum(weights)
        v = sum(w * e["valence"] for w, e in zip(weights, recent)) / wsum
        en = sum(w * e["energy"] for w, e in zip(weights, recent)) / wsum
        s = sum(w * e["stress"] for w, e in zip(weights, recent)) / wsum
        cues = []
        said = [h for e in recent[-3:] for h in _hits(e)]
        if said:
            cues.append("said " + ", ".join(f"'{w}'" for w in dict.fromkeys(said)))

        voiced = [json.loads(e["voice"]) for e in evs if e["voice"]]
        last_voice = json.loads(recent[-1]["voice"]) if recent[-1]["voice"] else None
        if last_voice and len(voiced) >= BASELINE_MIN:
            z = {k: _z(last_voice.get(k), [x.get(k) for x in voiced[:-1]], SD_FLOOR[k])
                 for k in ("loudness_db", "rate_wps", "pitch_var", "pause_ratio")}
            voice_energy = _mean([x for x in (z["loudness_db"], z["rate_wps"], z["pitch_var"])
                                  if x is not None]) / 2
            en = 0.5 * en + 0.5 * max(-1.0, min(1.0, voice_energy))
            if (z["rate_wps"] or 0) > 1 and (z["loudness_db"] or 0) > 1:
                s = min(1.0, s + 0.25)
            cues += _voice_cues(z)
        mood = label(v, en, s)
        return {"mood": mood, "valence": round(v, 2), "energy": round(en, 2),
                "stress": round(s, 2), "cues": cues, "samples": len(recent)}

    def insights(self) -> list[dict]:
        if self._since_refresh >= self.refresh_every or not self._cached:
            self.refresh()
        return self._cached

    def refresh(self) -> list[dict]:
        now = self.clock()
        found = [i.as_dict() for i in all_insights(self.events(days=60), now)]
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM insights")
            conn.executemany("INSERT INTO insights (created_at, kind, text, strength) "
                             "VALUES (?,?,?,?)",
                             [(now, i["kind"], i["text"], i["strength"]) for i in found])
        self._cached = found
        self._since_refresh = 0
        return found

    def likely_now(self) -> list[tuple[str, float]]:
        evs = self.events(days=60)
        if len(evs) < 15:
            return []
        local = self._local(self.clock())
        return [(t, p) for t, p in RoutineModel(evs).predict(local.hour, local.weekday())[:2]
                if p >= 0.4]

    def mood_by_day(self, days: int = 7) -> list[dict]:
        out = {}
        for e in self.events(days=days):
            out.setdefault(e["day"], []).append(e)
        return [{"day": d, "mood": label(_mean([e["valence"] for e in es]),
                                         _mean([e["energy"] for e in es]),
                                         _mean([e["stress"] for e in es])),
                 "valence": round(_mean([e["valence"] for e in es]), 2),
                 "stress": round(_mean([e["stress"] for e in es]), 2), "talks": len(es)}
                for d, es in sorted(out.items())]

    # -- output: back into Riya ---------------------------------------------
    def prompt_block(self, address: str = "sir") -> str:
        try:
            return self._prompt_block(address)
        except Exception:
            logger.exception("insight prompt failed")
            return ""

    def _prompt_block(self, address: str) -> str:
        parts = []
        state = self.current_state()
        if state and state["mood"] != "neutral":
            cue = f" ({'; '.join(state['cues'])})" if state["cues"] else ""
            parts.append(f"How {address} seems right now: {state['mood']}{cue}. This is a guess "
                         "from their words and voice: let it shape your tone, never announce it "
                         "or say you analysed them. If it really matters, ask lightly.")
            if state["mood"] in TONE:
                parts.append("Tone: " + TONE[state["mood"]])
        found = self.insights()
        if found:
            parts.append(f"Patterns you've noticed about {address} over time (background; bring "
                         "one up only when it genuinely helps, in your own words):\n" +
                         "\n".join(f"- {i['text']}" for i in found))
        likely = self.likely_now()
        if likely:
            parts.append("At this time they often want: " +
                         ", ".join(f"{_name(t)}" for t, _ in likely) + ".")
        if not parts:
            return ""
        return "\nWhat you've learned from watching how they are:\n" + "\n".join(parts) + "\n"


def _hits(event: dict) -> list[str]:
    # Recompute the lexicon hits from the stored keywords (we don't keep raw text).
    from .mood import LEXICON
    return [w for w in (event.get("keywords") or "").split(",") if w in LEXICON
            and abs(LEXICON[w][0]) + LEXICON[w][2] >= 0.5][:3]


# Smallest spread we trust: below this, "different from usual" is just noise.
SD_FLOOR = {"loudness_db": 2.0, "rate_wps": 0.3, "pitch_var": 0.3, "pause_ratio": 0.05}


def _z(x, history, floor: float = 1e-6):
    hist = [h for h in history if h is not None]
    if x is None or len(hist) < BASELINE_MIN:
        return None
    sd = max(_std(hist), floor)
    return (x - _mean(hist)) / sd


def _voice_cues(z: dict) -> list[str]:
    cues = []
    loud, rate, var = z.get("loudness_db"), z.get("rate_wps"), z.get("pitch_var")
    if loud is not None and rate is not None:
        if loud < -1 and rate < -1:
            cues.append("speaking quieter and slower than usual")
        elif loud > 1 and rate > 1:
            cues.append("speaking louder and faster than usual")
        elif rate > 1.3:
            cues.append("speaking faster than usual")
        elif rate < -1.3:
            cues.append("speaking slower than usual")
    if var is not None and var < -1.3:
        cues.append("voice flatter than usual")
    return cues
