"""
Looking at a camera frame with a vision-capable model.

Works with OpenAI (gpt-4.1 / 4.1-mini / 4o) and Anthropic models. Text-only
local models (Qwen3 8B) can't see; point VISION_MODEL at a vision model, or
use a local vision model later (Qwen2.5-VL via MLX).
"""

from __future__ import annotations

import base64

VISION_SYSTEM = """You are the eyes of a voice assistant riding along with its user \
(often on a motorcycle in Indian traffic). Describe what matters in this camera frame \
for the question, in 1-3 short spoken sentences: vehicles, people, road condition, \
signs, signals, hazards, distances only as rough estimates. Never claim precision you \
can't have from one image; if something is unclear, say so. Never tell the user to make \
a risky manoeuvre (squeezing through a gap, overtaking, running a signal)."""


def describe(jpeg: bytes, question: str, llm_cfg, model: str = "") -> str:
    b64 = base64.b64encode(jpeg).decode()
    model = model or llm_cfg.model
    provider = llm_cfg.provider.lower()
    question = (question or "What do you see?")[:500]
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=llm_cfg.api_key or None, timeout=30)
        resp = client.messages.create(
            model=model, max_tokens=250, system=VISION_SYSTEM,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": b64}},
                {"type": "text", "text": question}]}])
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    from openai import OpenAI
    client = OpenAI(api_key=llm_cfg.api_key or "not-needed",
                    base_url=llm_cfg.base_url or None, timeout=30)
    resp = client.chat.completions.create(
        model=model, max_tokens=250, temperature=0.2,
        messages=[{"role": "system", "content": VISION_SYSTEM},
                  {"role": "user", "content": [
                      {"type": "text", "text": question},
                      {"type": "image_url", "image_url": {
                          "url": f"data:image/jpeg;base64,{b64}", "detail": "low"}}]}])
    return (resp.choices[0].message.content or "").strip()
