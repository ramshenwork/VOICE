"""Mood reading, pattern learning and the feedback loop."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from insights.engine import InsightEngine
from insights.mood import label, text_mood, voice_features
from insights.patterns import (RoutineModel, late_nights, mood_slots, mood_trend,
                               reply_feedback, routines, topic_drift, topic_mood)
from insights.topics import keywords, topic_of
from tools.insights import InsightsTool

DAY = 86400.0
# Monday 2026-11-23 00:00 IST
MONDAY = 1795372200.0


def ev(ts, hour, weekday, topic="chat", valence=0.0, energy=0.0, stress=0.0, mood="neutral",
       keywords="", reply_words=10, feedback=None, day=None):
    return {"ts": ts, "hour": hour, "weekday": weekday, "topic": topic, "valence": valence,
            "energy": energy, "stress": stress, "mood": mood, "keywords": keywords,
            "reply_words": reply_words, "feedback": feedback,
            "day": day or f"d{int(ts // DAY)}"}


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


# -- text mood --------------------------------------------------------------
def test_text_mood_reads_obvious_states():
    assert text_mood("I'm so exhausted today").energy < -0.4
    assert text_mood("deadline tomorrow and I'm stressed").stress > 0.6
    assert text_mood("that's awesome, I won!").valence > 0.6
    assert text_mood("what's the weather").hits == []


def test_negation_and_hinglish():
    assert text_mood("I'm not happy with this").valence < 0
    assert text_mood("bahut thak gaya yaar").energy < -0.4
    assert text_mood("aaj mast din tha").valence > 0.3


def test_telugu_and_self_talk():
    assert text_mood("chala alasipoyanu ra").energy < -0.5
    assert text_mood("aaj keka undi").valence > 0.5
    assert text_mood("I feel like such a failure, everyone is ahead").valence < -0.4


def test_labels():
    assert label(0, 0, 0.7) == "stressed"
    assert label(-0.6, 0.5, 0.2) == "frustrated"
    assert label(-0.5, 0, 0) == "low"
    assert label(0, -0.6, 0) == "tired"
    assert label(0.6, 0.5, 0) == "upbeat"
    assert label(0.05, 0.1, 0.1) == "neutral"


# -- voice ------------------------------------------------------------------
def _tone(freq, secs=2.0, amp=0.3, sr=16000, gap=0.0):
    t = np.arange(int(sr * secs)) / sr
    x = amp * np.sin(2 * math.pi * freq * t)
    if gap:
        x = np.concatenate([x, np.zeros(int(sr * gap))])
    return x.astype(np.float32)


def test_voice_features_from_audio():
    f = voice_features(_tone(180, gap=1.0), 16000, words=6)
    assert f is not None
    assert 160 < f.pitch_hz < 200
    assert 0.25 < f.pause_ratio < 0.45
    assert f.rate_wps == pytest.approx(3.0, rel=0.25)
    loud = voice_features(_tone(180, amp=0.6), 16000, 6)
    quiet = voice_features(_tone(180, amp=0.05), 16000, 6)
    assert loud.loudness_db > quiet.loudness_db + 15


def test_voice_features_skip_tiny_clips():
    assert voice_features(_tone(180, secs=0.3), 16000, 4) is None
    assert voice_features(_tone(180), 16000, 1) is None


# -- topics -----------------------------------------------------------------
def test_topics_and_keywords():
    assert topic_of("anything", ["get_weather"]) == "weather"
    assert topic_of("I have a meeting with my manager") == "work"
    assert topic_of("hmm okay") == "chat"
    assert "helmet" in keywords("how's the helmet project going")
    assert "the" not in keywords("the the helmet")


# -- patterns ---------------------------------------------------------------
def test_routine_found_in_morning_weather():
    events = [ev(MONDAY + d * DAY + 8 * 3600, 8 + d % 2, d % 7, "weather") for d in range(8)]
    found = routines(events)
    assert found and "weather" in found[0].text and "8am" in found[0].text


def test_no_routine_from_scattered_use():
    events = [ev(MONDAY + d * DAY, (d * 5) % 24, d % 7, "weather") for d in range(8)]
    assert routines(events) == []


def test_naive_bayes_predicts_by_time():
    events = ([ev(MONDAY + d * DAY, 8, d % 5, "weather") for d in range(10)] +
              [ev(MONDAY + d * DAY, 20, d % 5, "food") for d in range(10)])
    assert RoutineModel(events).predict(8, 1)[0][0] == "weather"
    assert RoutineModel(events).predict(20, 1)[0][0] == "food"


def test_monday_blues_detected():
    events = []
    for w in range(4):
        for d in range(7):
            v = -0.6 if d == 0 else 0.3
            events.append(ev(MONDAY + (w * 7 + d) * DAY, 10, d, valence=v + 0.05 * (w % 2)))
    texts = [i.text for i in mood_slots(events)]
    assert any("Mondays" in t and "lower" in t for t in texts)


def test_mood_trend_and_topic_mood():
    now = MONDAY + 30 * DAY
    events = [ev(now - (4 + i) * DAY, 10, 0, "work" if i % 2 else "fun",
                 valence=0.4 if i % 2 == 0 else 0.0, stress=0.6 if i % 2 else 0.0)
              for i in range(20)]
    events += [ev(now - i * 3600, 10, 0, valence=-0.5) for i in range(1, 5)]
    assert any("lower than usual" in i.text for i in mood_trend(events, now))
    texts = [i.text for i in topic_mood(events)]
    assert any("work" in t and "stress" in t for t in texts)
    assert any("fun" in t for t in texts)


def test_topic_drift_and_late_nights():
    now = MONDAY + 40 * DAY
    old = [ev(now - (15 + i) * DAY, 18, 2, "health") for i in range(5)]
    week = [ev(now - i * DAY, 2, 3, "money", keywords="helmet,launch", day=f"x{i}")
            for i in range(4)]
    texts = [i.text for i in topic_drift(old + week, now)]
    assert any("spending" in t and "this week" in t for t in texts)
    assert any("health" in t and "10 days" in t for t in texts)
    assert any("helmet" in t for t in texts)
    assert late_nights(week, now)


def test_feedback_loop_prefers_short_replies():
    events = ([ev(MONDAY + i, 10, 0, reply_words=12, feedback=0.6) for i in range(5)] +
              [ev(MONDAY + i, 10, 0, reply_words=70, feedback=-0.6) for i in range(5)])
    found = reply_feedback(events)
    assert found and found[0].text.startswith("Short")


def test_not_enough_data_says_nothing():
    events = [ev(MONDAY + i * 3600, 10, 0, "work", valence=-0.9) for i in range(3)]
    now = MONDAY + DAY
    assert (routines(events) + mood_slots(events) + mood_trend(events, now) +
            topic_mood(events) + reply_feedback(events)) == []


# -- engine: the full loop ---------------------------------------------------
def reply(text="Okay.", tools=()):
    return SimpleNamespace(text=text, tools_used=list(tools))


def test_engine_records_and_feeds_back(tmp_path):
    clock = Clock(MONDAY + 10 * 3600)
    eng = InsightEngine(tmp_path / "a.db", clock=clock)
    eng.record("ugh I'm so stressed, deadline tomorrow", reply("That sounds like a lot."))
    state = eng.current_state()
    assert state["mood"] == "stressed"
    block = eng.prompt_block("boss")
    assert "stressed" in block and "Be calm and brief" in block
    assert "never announce it" in block


def test_engine_feedback_marks_previous_reply(tmp_path):
    clock = Clock(MONDAY)
    eng = InsightEngine(tmp_path / "a.db", clock=clock)
    eng.record("what should I eat", reply(" ".join(["word"] * 60)))
    clock.t += 30
    eng.record("no, too long, just tell me", reply("Dal rice."))
    clock.t += 30
    eng.record("perfect, thanks", reply("Enjoy."))
    evs = eng.events()
    assert evs[0]["feedback"] < 0 and evs[0]["reply_words"] == 60
    assert evs[1]["feedback"] > 0
    assert evs[2]["feedback"] is None
    clock.t += 3600
    eng.record("hi", reply("Hey."))
    assert eng.events()[2]["feedback"] is None  # too long ago to count


def test_engine_voice_baseline(tmp_path):
    clock = Clock(MONDAY)
    eng = InsightEngine(tmp_path / "a.db", clock=clock)
    tr = SimpleNamespace(text="one two three four five six", language="en")
    for i in range(10):  # her normal: steady volume
        clock.t += 3600
        eng.observe_voice(_tone(170 + i, amp=0.25 + 0.01 * i, gap=0.2 + 0.03 * i), 16000, tr)
        eng.record("what's the plan for today", reply())
    clock.t += 3600
    eng.observe_voice(_tone(170, amp=0.02, secs=3.5, gap=1.5), 16000, tr)  # quiet + slow
    eng.record("what's the plan for today", reply())
    state = eng.current_state()
    assert any("quieter and slower" in c for c in state["cues"])
    stored = json.loads(eng.events()[-1]["voice"])
    assert stored["loudness_db"] < -25 and eng.events()[-1]["language"] == "en"


def test_stale_voice_not_attached(tmp_path):
    clock = Clock(MONDAY)
    eng = InsightEngine(tmp_path / "a.db", clock=clock)
    eng.observe_voice(_tone(170), 16000, SimpleNamespace(text="a b c d", language="en"))
    clock.t += 120
    eng.record("typed message", reply())
    assert eng.events()[0]["voice"] == ""


def test_engine_never_raises(tmp_path):
    eng = InsightEngine(tmp_path / "a.db")
    eng.record(None, None)  # garbage in: logged, not raised
    eng.observe_voice("not audio", 16000, None)
    assert isinstance(eng.prompt_block(), str)


def test_patterns_reach_prompt_and_tool(tmp_path):
    clock = Clock(MONDAY)
    eng = InsightEngine(tmp_path / "a.db", clock=clock)
    for d in range(10):
        clock.t = MONDAY + d * DAY + 8.5 * 3600
        eng.record("weather today?", reply("Sunny.", ["get_weather"]))
    clock.t = MONDAY + 12 * DAY + 8 * 3600
    block = eng.prompt_block()
    assert "weather" in block and "Patterns" in block
    tool = InsightsTool(eng)
    out = tool.execute(action="patterns").to_model_payload()
    assert "weather" in json.dumps(out)
    assert tool.execute(action="mood").ok
    assert tool.execute(action="forget").ok and eng.count() == 0


def test_agent_on_reply_hook():
    from agent.agent import Agent
    from agent.llm import LLMResponse
    from config import LLMConfig
    from tools.base import ToolRegistry

    class FakeLLM:
        def complete(self, system, messages, tools=None):
            return LLMResponse(text="Hello there.")

    seen = []
    a = Agent(LLMConfig(), ToolRegistry([]), on_reply=lambda u, r: seen.append((u, r.text)))
    a._llm = FakeLLM()
    a.respond("hi")
    assert seen == [("hi", "Hello there.")]


def test_system_prompt_includes_insights():
    from agent.prompts import build_system_prompt
    from config import AssistantConfig, ToolsConfig
    p = build_system_prompt(AssistantConfig(), ToolsConfig(), [], insights="\nPATTERN-BLOCK\n")
    assert "PATTERN-BLOCK" in p and "insights:" in p


def test_neutral_follow_up_keeps_mood(tmp_path):
    clock = Clock(MONDAY)
    eng = InsightEngine(tmp_path / "a.db", clock=clock)
    eng.record("ugh I'm so stressed, deadline tomorrow", reply())
    clock.t += 40
    eng.record("what should I do first", reply())
    clock.t += 40
    eng.record("how have I been lately", reply())
    assert eng.current_state()["mood"] == "stressed"
    clock.t += 3 * 3600
    assert eng.current_state() is None  # hours later, no stale guess
