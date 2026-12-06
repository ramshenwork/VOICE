"""
OpenAI's audio APIs, for servers too small to hold Whisper and Kokoro in RAM.

The key is OPENAI_API_KEY, or LLM_API_KEY when the LLM provider is OpenAI too,
so a cloud deploy needs only one key.
"""

from __future__ import annotations

import io
import os
import struct

import numpy as np


class CloudAudioError(RuntimeError):
    pass


def openai_key() -> str:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key and os.getenv("LLM_PROVIDER", "").strip().lower() == "openai":
        key = os.getenv("LLM_API_KEY", "").strip()
    return key


def openai_client(timeout_s: float = 30.0):
    key = openai_key()
    if not key:
        raise CloudAudioError("cloud audio needs OPENAI_API_KEY (or LLM_PROVIDER=openai "
                              "with LLM_API_KEY)")
    from openai import OpenAI
    return OpenAI(api_key=key, timeout=timeout_s, max_retries=1)


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(np.asarray(audio, np.float32).reshape(-1), -1.0, 1.0)
           * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    buf.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b"data" + struct.pack("<I", len(pcm)) + pcm)
    return buf.getvalue()
