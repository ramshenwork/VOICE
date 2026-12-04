"""Collecting conversations as fine-tuning data, and exporting them safely."""

import json
from types import SimpleNamespace

from training.collector import TrainingCollector
from training.export import export, fake_action, scrub


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def trace(user, reply, history=(), tool=None):
    msgs = list(history) + [{"role": "user", "content": user}]
    if tool:
        msgs += [{"role": "assistant", "content": None, "tool_calls": [{
                     "id": "c1", "type": "function",
                     "function": {"name": tool, "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": "c1", "content": '{"status": "ok"}'}]
    msgs.append({"role": "assistant", "content": reply})
    return {"system": "You are Riya.", "messages": msgs,
            "tools": [{"type": "function", "function": {"name": "calculate"}}]}


def say(c, clock, user, reply, tool=None, session="s1", gap=20):
    clock.t += gap
    c.record(trace(user, reply, tool=tool), user,
             SimpleNamespace(text=reply, tools_used=[tool] if tool else [], error=""),
             session=session)


def test_feedback_and_corrections(tmp_path):
    clock = Clock()
    c = TrainingCollector(tmp_path / "a.db", clock=clock)
    say(c, clock, "should I buy the X-T5?", "Long answer with three questions?")
    say(c, clock, "nope, too long. one line", "What's your budget?")
    say(c, clock, "not like that, you know my salary", "At 26k a month, wait till March.")
    say(c, clock, "perfect", "Good.")
    rows = c.rows()
    assert rows[0]["corrected"] and rows[0]["fixed_by"] == rows[1]["id"]
    assert rows[1]["corrected"]  # "not like that" is a correction too
    assert rows[2]["feedback"] > 0.2 and not rows[2]["corrected"]
    assert rows[3]["feedback"] is None
    assert c.stats()["corrected"] == 2


def test_sessions_and_time_gaps_dont_cross(tmp_path):
    clock = Clock()
    c = TrainingCollector(tmp_path / "a.db", clock=clock)
    say(c, clock, "hi", "Hey.", session="a")
    say(c, clock, "nope", "Okay.", session="b")  # another conversation
    say(c, clock, "hello", "Hi.", session="a", gap=3600)  # hours later
    assert all(r["feedback"] is None for r in c.rows()[:2])


def test_export_sft_and_preferences(tmp_path):
    clock = Clock()
    c = TrainingCollector(tmp_path / "a.db", clock=clock)
    say(c, clock, "18% GST on 45000?", "Eight thousand one hundred.", tool="calculate")
    say(c, clock, "great, thanks", "Anytime.")
    say(c, clock, "plan my evening", "A very long rambling plan.", session="s2")
    say(c, clock, "not like that, short", "Gym at 7, dinner, early night.", session="s2")
    say(c, clock, "love it", "Enjoy.", session="s2")
    out = tmp_path / "out"
    report = export(c, out)
    assert report["train"] + report["valid"] == 2 and report["preference_pairs"] == 1
    train = [json.loads(l) for f in ("train.jsonl", "valid.jsonl")
             for l in (out / f).read_text().splitlines()]
    roles = [[m["role"] for m in ex["messages"]] for ex in train]
    assert ["system", "user", "assistant", "tool", "assistant"] in roles  # tool use kept
    assert all(ex["tools"] for ex in train)
    pref = json.loads((out / "preferences.jsonl").read_text())
    assert pref["input"]["messages"][-1] == {"role": "user", "content": "plan my evening"}
    assert pref["preferred_output"][0]["content"].startswith("Gym at 7")
    assert pref["non_preferred_output"][0]["content"].startswith("A very long")
    # neutral replies only with the flag
    assert export(c, tmp_path / "o2", include_neutral=True)["dropped"]["unrated"] == 0


def test_fake_actions_never_become_examples(tmp_path):
    clock = Clock()
    c = TrainingCollector(tmp_path / "a.db", clock=clock)
    say(c, clock, "nice recipe", "Logged the recipe draft for later.")
    say(c, clock, "love it", "Enjoy.")
    assert fake_action(c.rows()[0])
    assert not fake_action({"tools_used": "notes", "reply": "Noted."})
    report = export(c, tmp_path / "out")
    assert report["dropped"]["fake_action"] == 1 and report["train"] == 0


def test_secrets_dropped_and_masked(tmp_path):
    clock = Clock()
    c = TrainingCollector(tmp_path / "a.db", clock=clock)
    say(c, clock, "my bank password is hunter2, remember it", "I won't store passwords.")
    say(c, clock, "thanks", "Sure.")
    say(c, clock, "email me at sushen.test@example.com or 9876543210", "Will do.")
    say(c, clock, "perfect", "Okay.")
    report = export(c, tmp_path / "out")
    assert report["dropped"]["secrets"] == 1
    text = (tmp_path / "out" / "train.jsonl").read_text() + \
        (tmp_path / "out" / "valid.jsonl").read_text()
    assert "example.com" not in text and "9876543210" not in text and "[email]" in text
    assert scrub("PAN ABCDE1234F card 4111 1111 1111 1111") == "PAN [pan] card [card]"


def test_collector_never_raises(tmp_path):
    c = TrainingCollector(tmp_path / "a.db")
    c.record(None, "x", None)  # garbage in: logged, not raised
    assert c.stats()["exchanges"] == 0


def test_pipeline_hook_records_trace(tmp_path, monkeypatch):
    from agent.agent import Agent
    from agent.llm import LLMResponse
    from agent.state import ConversationState
    from config import LLMConfig
    from tools.base import ToolRegistry

    class FakeLLM:
        def complete(self, system, messages, tools=None):
            return LLMResponse(text="Hey Sushen.")

    c = TrainingCollector(tmp_path / "a.db")
    a = Agent(LLMConfig(), ToolRegistry([]), ConversationState(), system_prompt="SYS")
    a._llm = FakeLLM()
    a.on_reply = lambda u, r: c.record(a.trace(), u, r, session=a.state.session_id)
    a.respond("hi")
    row = c.rows()[0]
    assert c.blob(row["system_hash"], as_json=False) == "SYS"
    assert c.messages(row) == [{"role": "user", "content": "hi"},
                               {"role": "assistant", "content": "Hey Sushen."}]


# -- open models ----------------------------------------------------------------
def test_think_blocks_never_spoken():
    from agent.llm import ThinkFilter, strip_think
    f = ThinkFilter()
    chunks = ["<th", "ink>should I men", "tion salary?</thi", "nk>At 26k, wait", " till March. <", "3"]
    assert "".join(f.feed(c) for c in chunks) + f.flush() == "At 26k, wait till March. <3"
    assert strip_think("<think>\nhmm\n</think>\n\nSure.") == "Sure."
    assert strip_think("No thinking here.") == "No thinking here."
    f = ThinkFilter()
    assert f.feed("<think>never closed") + f.flush() == ""  # unfinished thought is dropped


def test_extra_body_reaches_local_server():
    from agent.llm import OpenAILLM
    from config import LLMConfig
    cfg = LLMConfig(provider="openai_compatible", base_url="http://127.0.0.1:8080/v1",
                    model="mlx-community/Qwen3-8B-4bit",
                    extra_body='{"chat_template_kwargs": {"enable_thinking": false}}')
    kw = OpenAILLM(cfg)._kwargs("sys", [{"role": "user", "content": "hi"}], None)
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert kw["model"] == "mlx-community/Qwen3-8B-4bit"
