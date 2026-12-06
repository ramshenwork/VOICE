"""The slim cloud setup: OpenAI speech in/out, loudness VAD, no torch."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from stt.engine import STTEngine
from tts.engine import TTSEngine
from vad.detector import EnergyVAD, VADController, VADEvent


class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.audio = SimpleNamespace(
            transcriptions=SimpleNamespace(create=self._transcribe),
            speech=SimpleNamespace(create=self._speak))

    def _transcribe(self, **kw):
        self.calls.append(("stt", kw))
        return SimpleNamespace(text=" Hey Riya, how's the weather? ")

    def _speak(self, **kw):
        self.calls.append(("tts", kw))
        pcm = (np.sin(np.arange(2400) / 5) * 8000).astype("<i2").tobytes()
        return SimpleNamespace(content=pcm)


def _stt_cfg(**kw):
    base = dict(engine="openai", model="gpt-4o-mini-transcribe", language="en",
                prompt="Hey Riya.", min_audio_ms=300)
    return SimpleNamespace(**{**base, **kw})


def test_cloud_stt_sends_wav_and_returns_text():
    stt = STTEngine(_stt_cfg())
    fake = stt._model = FakeOpenAI()
    out = stt.transcribe(np.zeros(16000, np.float32), 16000)
    assert out.text == "Hey Riya, how's the weather?"
    kind, kw = fake.calls[0]
    assert kind == "stt" and kw["model"] == "gpt-4o-mini-transcribe"
    name, wav = kw["file"]
    assert wav[:4] == b"RIFF" and len(wav) == 44 + 32000
    assert kw["language"] == "en" and kw["prompt"] == "Hey Riya."
    # too short never costs an API call
    assert stt.transcribe(np.zeros(1000, np.float32), 16000).text == ""
    assert len(fake.calls) == 1


def test_cloud_tts_returns_24k_float_audio():
    cfg = SimpleNamespace(engine="openai", sample_rate=24000, speed=1.0,
                          openai_model="gpt-4o-mini-tts", openai_voice="nova",
                          openai_instructions="warm")
    tts = TTSEngine(cfg)
    tts._backend, tts._openai, tts.sample_rate = "openai", FakeOpenAI(), 24000
    audio = tts.synthesize("Hello Sushen. Ride safe.")
    assert audio.dtype == np.float32 and audio.size == 2 * 2400  # one call per sentence
    assert np.abs(audio).max() <= 1.0
    kw = tts._openai.calls[0][1]
    assert kw["response_format"] == "pcm" and kw["instructions"] == "warm"


def test_cloud_key_falls_back_to_llm_key(monkeypatch):
    from audio import cloud
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    assert cloud.openai_key() == "test-key"
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert cloud.openai_key() == ""


def test_energy_vad_finds_one_utterance_in_noise():
    sr = 16000
    rng = np.random.default_rng(0)
    quiet = rng.normal(0, 0.002, sr * 2).astype(np.float32)      # room tone
    t = np.arange(int(sr * 1.5)) / sr
    voice = (0.2 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 4 * t))
             ).astype(np.float32) + rng.normal(0, 0.002, t.size).astype(np.float32)
    audio = np.concatenate([quiet, voice, quiet])
    cfg = SimpleNamespace(engine="energy", speech_threshold=0.5, silence_threshold=0.35,
                          min_speech_ms=250, min_silence_ms=700, pre_speech_pad_ms=300,
                          post_speech_pad_ms=200, max_utterance_ms=20000)
    vad = VADController(cfg, sr)
    assert isinstance(vad.model, EnergyVAD)
    events = []
    for i in range(0, audio.size, 1600):
        events += [r for r in vad.process(audio[i:i + 1600]) if r.event in
                   (VADEvent.SPEECH_STARTED, VADEvent.SPEECH_ENDED)]
    assert [e.event for e in events] == [VADEvent.SPEECH_STARTED, VADEvent.SPEECH_ENDED]
    assert 1.3 < events[1].segment_duration_s < 2.6


def test_server_starts_without_torch(tmp_path):
    """Imports and builds the whole pipeline with torch, Whisper and Kokoro
    made unimportable, the way the Starter-plan server runs."""
    code = f"""
import sys
for m in ("torch", "faster_whisper", "kokoro", "silero_vad", "sounddevice", "soundfile"):
    sys.modules[m] = None
import os
os.environ.update(VAD_ENGINE="energy", STT_ENGINE="openai", TTS_ENGINE="openai",
                  LLM_PROVIDER="openai", LLM_API_KEY="test-key", OPENAI_API_KEY="",
                  DATABASE_PATH="{tmp_path}/a.db", LENS_DIR="{tmp_path}/lens",
                  PROFILE_PATH="{tmp_path}/none.md", WEB_PASSWORD_HASH="")
import server.app as web
from pipeline import Pipeline
p = Pipeline(web.cfg)
p.vad.load(); p.stt.load(); p.tts.load()
assert p.tts.backend == "openai" and p.stt.cloud
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120)
    assert out.stdout.strip().endswith("ok"), out.stderr[-2000:]


def test_server_starts_even_without_a_key(tmp_path):
    code = f"""
import sys
for m in ("torch", "faster_whisper", "kokoro", "silero_vad"):
    sys.modules[m] = None
import os
os.environ.update(VAD_ENGINE="energy", STT_ENGINE="openai", TTS_ENGINE="openai",
                  LLM_PROVIDER="openai", LLM_API_KEY="", OPENAI_API_KEY="",
                  DATABASE_PATH="{tmp_path}/a.db", LENS_DIR="{tmp_path}/lens")
import dotenv; dotenv.load_dotenv = lambda *a, **k: False
from config import load_config
from pipeline import Pipeline
Pipeline(load_config()).warmup()
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120)
    assert out.stdout.strip().endswith("ok"), out.stderr[-2000:]
