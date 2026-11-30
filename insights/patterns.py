"""
Learning the user's patterns from their own history.

Everything here is a pure function over a list of event dicts (one per thing
the user said), so it is easy to test and costs milliseconds. The models are
deliberately small and explainable -- each finding comes with the evidence
behind it and a strength, and nothing is reported until there's enough data
for it not to be noise:

  routines        when in the day each topic tends to come up (circular
                  hour histogram, best 3-hour window)
  RoutineModel    naive Bayes: given the hour and weekday, what is the user
                  likely to want right now
  mood_slots      weekdays / times of day when mood is reliably off their
                  norm (mean difference with a t-like test)
  mood_trend      the last few days vs their 30-day baseline
  topic_mood      which subjects lift or sink their mood
  topic_drift     what's new on their mind, what they've stopped mentioning
  late_nights     being up past midnight repeatedly
  reply_feedback  the closed loop: which way of replying gets fewer
                  corrections, overall and when they're stressed or tired
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

DAY = 86400.0
WEEKDAYS = ["Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays", "Saturdays", "Sundays"]
BUCKETS = [("late at night", range(0, 5)), ("early morning", range(5, 8)),
           ("in the morning", range(8, 12)), ("around midday", range(12, 15)),
           ("in the afternoon", range(15, 18)), ("in the evening", range(18, 22)),
           ("late evening", range(22, 24))]
TOPIC_NAMES = {"money": "spending", "chat": "just chatting", "self": "how you're doing",
               "maths": "calculations", "memory": "things to remember"}


def bucket_of(hour: int) -> int:
    for i, (_, hours) in enumerate(BUCKETS):
        if hour in hours:
            return i
    return 0


@dataclass
class Insight:
    kind: str
    text: str
    strength: float  # 0..1: how sure / how notable

    def as_dict(self) -> dict:
        return {"kind": self.kind, "text": self.text, "strength": round(self.strength, 2)}


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _name(topic: str) -> str:
    return TOPIC_NAMES.get(topic, topic)


def _hour_label(h: int) -> str:
    h %= 24
    suffix = "am" if h < 12 else "pm"
    return f"{(h % 12) or 12}{suffix}"


# -- routines ---------------------------------------------------------------
def routines(events: list[dict], min_n: int = 5) -> list[Insight]:
    by_topic: dict[str, list[int]] = defaultdict(list)
    for e in events:
        if e["topic"] not in ("chat", "self"):
            by_topic[e["topic"]].append(int(e["hour"]))
    out = []
    for topic, hours in by_topic.items():
        n = len(hours)
        if n < min_n:
            continue
        hist = Counter(hours)
        best_start, best = 0, 0
        for start in range(24):  # circular 3-hour window
            c = sum(hist[(start + k) % 24] for k in range(3))
            # on ties, prefer the window that starts where the activity starts
            if c > best or (c == best and hist[start] and not hist[best_start]):
                best_start, best = start, c
        share = best / n
        if share >= 0.55:
            out.append(Insight(
                "routine",
                f"Usually brings up {_name(topic)} between {_hour_label(best_start)} and "
                f"{_hour_label(best_start + 3)} ({best} of {n} times).",
                min(1.0, share * min(1.0, n / 12))))
    return out


class RoutineModel:
    """Naive Bayes over (time-of-day bucket, weekday-vs-weekend) -> topic."""

    def __init__(self, events: list[dict]):
        self.events = [e for e in events if e["topic"] not in ("chat", "self")]
        self.topics = Counter(e["topic"] for e in self.events)
        self.bucket = defaultdict(Counter)
        self.daytype = defaultdict(Counter)
        for e in self.events:
            self.bucket[e["topic"]][bucket_of(int(e["hour"]))] += 1
            self.daytype[e["topic"]][int(e["weekday"]) >= 5] += 1

    def predict(self, hour: int, weekday: int) -> list[tuple[str, float]]:
        total = len(self.events)
        if total == 0:
            return []
        b, wk = bucket_of(hour), weekday >= 5
        scores = {}
        for t, n in self.topics.items():
            p = n / total
            p *= (self.bucket[t][b] + 1) / (n + len(BUCKETS))
            p *= (self.daytype[t][wk] + 1) / (n + 2)
            scores[t] = p
        z = sum(scores.values())
        return sorted(((t, s / z) for t, s in scores.items()), key=lambda x: -x[1])


# -- mood -------------------------------------------------------------------
def _slot_findings(events, key, labels, kind, metric="valence", min_n=4) -> list[Insight]:
    vals = [e[metric] for e in events]
    if len(vals) < 12:
        return []
    overall = _mean(vals)
    groups = defaultdict(list)
    for e in events:
        groups[key(e)].append(e[metric])
    out = []
    for g, xs in groups.items():
        if len(xs) < min_n:
            continue
        diff = _mean(xs) - overall
        sd = _std(xs) or 0.25
        t = diff / (sd / math.sqrt(len(xs)))
        if abs(diff) >= 0.15 and abs(t) >= 2.0:
            if metric == "stress":
                if diff <= 0:
                    continue
                text = f"More stressed than usual {labels[g]}."
            else:
                text = (f"Tends to sound lower than usual {labels[g]}." if diff < 0 else
                        f"Usually in a better mood {labels[g]}.")
            out.append(Insight(kind, text, min(1.0, abs(diff) * 1.5 * min(1.0, len(xs) / 10))))
    return out


def mood_slots(events: list[dict]) -> list[Insight]:
    day_labels = {i: f"on {d}" for i, d in enumerate(WEEKDAYS)}
    bucket_labels = {i: b[0] for i, b in enumerate(BUCKETS)}
    out = _slot_findings(events, lambda e: int(e["weekday"]), day_labels, "mood_day")
    out += _slot_findings(events, lambda e: bucket_of(int(e["hour"])), bucket_labels, "mood_time")
    out += _slot_findings(events, lambda e: int(e["weekday"]), day_labels, "stress_day",
                          metric="stress")
    return out


def mood_trend(events: list[dict], now: float) -> list[Insight]:
    recent = [e for e in events if now - e["ts"] <= 3 * DAY]
    base = [e for e in events if 3 * DAY < now - e["ts"] <= 30 * DAY]
    if len(recent) < 3 or len(base) < 8:
        return []
    out = []
    for metric, low_text, high_text in (
            ("valence", "Mood has been lower than usual the last few days.",
             "Has been in a better mood than usual the last few days."),
            ("stress", "", "Has been more stressed than usual the last few days."),
            ("energy", "Has had less energy than usual the last few days.", "")):
        diff = _mean([e[metric] for e in recent]) - _mean([e[metric] for e in base])
        text = low_text if diff < 0 else high_text
        if abs(diff) >= 0.2 and text:
            out.append(Insight("trend", text, min(1.0, abs(diff) * 2)))
    return out


def topic_mood(events: list[dict], min_n: int = 4) -> list[Insight]:
    if len(events) < 12:
        return []
    overall_v = _mean([e["valence"] for e in events])
    overall_s = _mean([e["stress"] for e in events])
    groups = defaultdict(list)
    for e in events:
        if e["topic"] not in ("chat", "self"):
            groups[e["topic"]].append(e)
    out = []
    for topic, es in groups.items():
        if len(es) < min_n:
            continue
        dv = _mean([e["valence"] for e in es]) - overall_v
        ds = _mean([e["stress"] for e in es]) - overall_s
        if ds >= 0.2:
            out.append(Insight("topic_mood", f"Talking about {_name(topic)} usually stresses them.",
                               min(1.0, ds * 2)))
        elif dv <= -0.2:
            out.append(Insight("topic_mood", f"Mood dips when {_name(topic)} comes up.",
                               min(1.0, -dv * 2)))
        elif dv >= 0.25:
            out.append(Insight("topic_mood", f"Lights up when talking about {_name(topic)}.",
                               min(1.0, dv * 2)))
    return out


# -- what's on their mind ---------------------------------------------------
def topic_drift(events: list[dict], now: float) -> list[Insight]:
    week = [e for e in events if now - e["ts"] <= 7 * DAY]
    before = [e for e in events if 7 * DAY < now - e["ts"] <= 28 * DAY]
    out = []
    wc, bc = Counter(e["topic"] for e in week), Counter(e["topic"] for e in before)
    for topic, n in wc.items():
        if topic in ("chat", "self") or n < 3:
            continue
        rate_now = n / max(1, len(week))
        rate_before = (bc[topic] + 0.5) / max(1, len(before) + 1)
        if before and rate_now >= 2 * rate_before:
            out.append(Insight("drift", f"Has been talking about {_name(topic)} a lot this week.",
                               min(1.0, 0.4 + n / 15)))
    last10 = {e["topic"] for e in events if now - e["ts"] <= 10 * DAY}
    older = Counter(e["topic"] for e in events if 10 * DAY < now - e["ts"] <= 45 * DAY)
    for topic, n in older.items():
        if topic not in ("chat", "self", "maths") and n >= 4 and topic not in last10:
            out.append(Insight("drift", f"Hasn't brought up {_name(topic)} in over 10 days "
                                        f"(used to, {n} times before).", min(1.0, 0.3 + n / 20)))
    # recurring words: what they keep coming back to lately
    kw = Counter()
    for e in events:
        if now - e["ts"] <= 14 * DAY:
            kw.update(set(filter(None, (e.get("keywords") or "").split(","))))
    common = [w for w, c in kw.most_common(6) if c >= 3]
    if common:
        out.append(Insight("on_mind", "Keeps coming back to: " + ", ".join(common) + ".",
                           min(1.0, 0.3 + len(common) / 10)))
    return out


def late_nights(events: list[dict], now: float) -> list[Insight]:
    nights = {e["day"] for e in events if now - e["ts"] <= 7 * DAY and int(e["hour"]) < 4}
    if len(nights) >= 3:
        return [Insight("sleep", f"Has been up past midnight {len(nights)} nights this week.",
                        min(1.0, len(nights) / 5))]
    return []


# -- the feedback loop ------------------------------------------------------
def reply_feedback(events: list[dict], short_words: int = 25) -> list[Insight]:
    rated = [e for e in events if e.get("feedback") is not None and e.get("reply_words")]
    out = []

    def compare(es, context):
        short = [e["feedback"] for e in es if e["reply_words"] <= short_words]
        long_ = [e["feedback"] for e in es if e["reply_words"] > short_words]
        if len(short) >= 4 and len(long_) >= 4:
            diff = _mean(short) - _mean(long_)
            if abs(diff) >= 0.3:
                better = "Short, to-the-point replies" if diff > 0 else "Fuller, more detailed replies"
                out.append(Insight("feedback", f"{better} land better{context} "
                                               "(fewer corrections, better reactions).",
                                   min(1.0, abs(diff))))

    compare(rated, "")
    compare([e for e in rated if e["mood"] in ("stressed", "tired", "frustrated")],
            " when they're stressed or tired")
    return out


def all_insights(events: list[dict], now: float, limit: int = 8) -> list[Insight]:
    found = (reply_feedback(events) + mood_trend(events, now) + late_nights(events, now) +
             mood_slots(events) + topic_mood(events) + topic_drift(events, now) +
             routines(events))
    found.sort(key=lambda i: -i.strength)
    seen, out = set(), []
    for i in found:
        if i.text not in seen:
            seen.add(i.text)
            out.append(i)
    return out[:limit]
