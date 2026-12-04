"""
Turn collected conversations into fine-tuning files.

    python -m training stats
    python -m training export                 # -> data/training/
    python -m training export --include-neutral --out somewhere/

Writes, in OpenAI chat format (also what mlx-lm, Unsloth and axolotl read):

    train.jsonl, valid.jsonl   supervised examples: {"messages": [...], "tools": [...]}
                               Each ends with one of Riya's replies you were happy
                               with: liked, or (with --include-neutral) simply not
                               corrected.
    preferences.jsonl          {"input": {...}, "preferred_output": [...],
                               "non_preferred_output": [...]}: a reply you
                               corrected, paired with the reply that fixed it.
                               OpenAI's DPO format.
    report.txt                 counts, and what was dropped and why.

Replies that claim an action no tool performed ("noted", "logged") are never
used as good examples. Secrets are scrubbed: examples mentioning passwords, OTPs, PINs or CVVs are
dropped outright; emails, phone numbers, card and ID numbers are masked.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .collector import TrainingCollector

DROP = re.compile(r"\b(password|passcode|otp|one[- ]time code|\bpin\b|cvv|api key|secret key)\b",
                  re.IGNORECASE)
MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[card]"),
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[id-number]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[pan]"),
    (re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)"), "[phone]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}"), "[key]"),
]


# A reply that says it did something ("logged", "noted", "saved") when no tool
# ran that turn is a made-up action. Training on it would teach the model to
# fake actions, so such replies are never used as good examples.
CLAIMS_ACTION = re.compile(
    r"\b(logged|noted|saved|added (it|that|this)|jotted|set (a|the|your) reminder|"
    r"reminder set|booked|scheduled it|i'?ve (saved|noted|added|logged|set|booked)|"
    r"(it'?s|that'?s) (saved|noted|logged))\b", re.IGNORECASE)


def fake_action(row: dict) -> bool:
    return not row["tools_used"] and bool(CLAIMS_ACTION.search(row["reply"] or ""))


def scrub(text: str) -> str:
    for pattern, repl in MASKS:
        text = pattern.sub(repl, text)
    return text


def _scrub_obj(obj):
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, list):
        return [_scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_obj(v) for k, v in obj.items()}
    return obj


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _unsafe(messages: list[dict]) -> bool:
    return any(DROP.search(m.get("content") or "") for m in messages)


def _conversation(c: TrainingCollector, row: dict) -> tuple[list[dict], list[dict]]:
    system = c.blob(row["system_hash"], as_json=False)
    tools = c.blob(row["tools_hash"])
    msgs = [{"role": "system", "content": system}] + c.messages(row)
    return msgs, tools


def _prompt_part(msgs: list[dict]) -> list[dict]:
    """Everything up to and including the last user message."""
    last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    return msgs[:last_user + 1]


def export(collector: TrainingCollector, out: Path, include_neutral: bool = False,
           valid_share: float = 0.1, seed: int = 7) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = collector.rows()
    by_id = {r["id"]: r for r in rows}
    sft, prefs = [], []
    dropped = {"corrected": 0, "unrated": 0, "error": 0, "secrets": 0, "disliked": 0,
               "fake_action": 0}

    for r in rows:
        if r["error"]:
            dropped["error"] += 1
            continue
        msgs, tools = _conversation(collector, r)
        if _unsafe(msgs):
            dropped["secrets"] += 1
            continue
        if r["corrected"]:
            dropped["corrected"] += 1
            fix = by_id.get(r["fixed_by"])
            if fix and not fix["corrected"] and not fix["error"] and not fake_action(fix):
                fix_msgs, _ = _conversation(collector, fix)
                if not _unsafe(fix_msgs):
                    prompt = _prompt_part(msgs)
                    prefs.append(_scrub_obj({
                        "input": {"messages": prompt, "tools": tools},
                        "preferred_output": [{"role": "assistant", "content": fix["reply"]}],
                        "non_preferred_output": [{"role": "assistant", "content": r["reply"]}],
                    }))
            continue
        if fake_action(r):
            dropped["fake_action"] += 1
            continue
        fb = r["feedback"]
        if fb is not None and fb < 0:
            dropped["disliked"] += 1
            continue
        if not ((fb is not None and fb > 0.2) or include_neutral):
            dropped["unrated"] += 1
            continue
        sft.append(_scrub_obj({"messages": msgs, "tools": tools}))

    rng = random.Random(seed)
    rng.shuffle(sft)
    n_valid = max(1, int(len(sft) * valid_share)) if len(sft) >= 2 else 0
    valid, train = sft[:n_valid], sft[n_valid:]
    for name, items in (("train.jsonl", train), ("valid.jsonl", valid),
                        ("preferences.jsonl", prefs)):
        (out / name).write_text("".join(_dumps(x) + "\n" for x in items), encoding="utf-8")

    report = {"conversations_logged": len(rows), "train": len(train), "valid": len(valid),
              "preference_pairs": len(prefs), "dropped": dropped, "out": str(out)}
    (out / "report.txt").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
