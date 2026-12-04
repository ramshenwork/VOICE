"""
Reading the user's mood from what they say and how they say it.

Two independent signals, both cheap enough to run on every utterance:

  text   a lexicon scorer (English, common Hinglish and Telugu), with negation and
         intensifiers. Gives valence (-1 sad/angry .. +1 happy), energy
         (-1 drained .. +1 hyped) and stress (0 .. 1).
  voice  loudness, speaking rate, pause ratio and pitch from the raw audio.
         Raw numbers mean nothing on their own (everyone has a different
         normal), so `insights.engine` compares them to *your* running
         baseline and only then turns them into "quieter and slower than usual".

Neither is a diagnosis. The result is a hint the assistant uses to pick its
tone, never something it announces as fact.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

import numpy as np

_TOKEN = re.compile(r"[a-z']+|[\U0001F300-\U0001FAFF☀-➿]")

# word -> (valence, energy, stress). Kept small and honest; tuned for speech.
LEXICON: dict[str, tuple[float, float, float]] = {
    # positive
    "good": (0.5, 0.1, 0), "great": (0.8, 0.4, 0), "awesome": (0.9, 0.6, 0),
    "amazing": (0.9, 0.6, 0), "nice": (0.5, 0.1, 0), "love": (0.8, 0.3, 0),
    "happy": (0.8, 0.3, 0), "excited": (0.8, 0.8, 0), "fun": (0.7, 0.5, 0),
    "cool": (0.4, 0.2, 0), "perfect": (0.8, 0.3, 0), "thanks": (0.4, 0, 0),
    "thank": (0.4, 0, 0), "relaxed": (0.6, -0.4, -0.3), "chill": (0.5, -0.3, -0.3),
    "finally": (0.3, 0.3, -0.2), "done": (0.3, 0, -0.2), "won": (0.8, 0.6, 0),
    "proud": (0.8, 0.4, 0), "yay": (0.8, 0.7, 0), "lol": (0.4, 0.3, 0),
    "haha": (0.5, 0.4, 0), "fantastic": (0.9, 0.5, 0), "best": (0.7, 0.3, 0),
    "mast": (0.7, 0.4, 0), "badhiya": (0.7, 0.3, 0), "accha": (0.3, 0, 0),
    "sahi": (0.5, 0.2, 0), "bindaas": (0.7, 0.4, 0), "jhakaas": (0.8, 0.5, 0),
    "superb": (0.8, 0.5, 0), "productive": (0.6, 0.3, -0.1), "motivated": (0.7, 0.6, 0),
    # negative / low
    "bad": (-0.5, 0, 0.2), "sad": (-0.8, -0.4, 0.2), "tired": (-0.4, -0.8, 0.2),
    "exhausted": (-0.6, -0.9, 0.4), "sleepy": (-0.2, -0.7, 0), "bored": (-0.4, -0.5, 0),
    "lonely": (-0.7, -0.4, 0.2), "upset": (-0.7, 0.2, 0.5), "angry": (-0.8, 0.7, 0.6),
    "annoyed": (-0.6, 0.4, 0.5), "irritated": (-0.6, 0.4, 0.5), "frustrated": (-0.7, 0.4, 0.6),
    "hate": (-0.8, 0.5, 0.4), "worst": (-0.8, 0.3, 0.4), "terrible": (-0.8, 0.2, 0.4),
    "awful": (-0.8, 0.1, 0.4), "sick": (-0.6, -0.6, 0.3), "ill": (-0.5, -0.5, 0.3),
    "headache": (-0.5, -0.4, 0.4), "drained": (-0.5, -0.8, 0.4), "lost": (-0.4, -0.2, 0.4),
    "ugh": (-0.5, 0.1, 0.4), "damn": (-0.4, 0.3, 0.3), "shit": (-0.5, 0.3, 0.4),
    "fuck": (-0.5, 0.5, 0.5), "fucked": (-0.7, 0.4, 0.6), "screwed": (-0.6, 0.2, 0.6),
    "failed": (-0.7, -0.1, 0.5), "fail": (-0.6, 0, 0.5), "broke": (-0.5, -0.1, 0.5),
    "bakwas": (-0.6, 0.2, 0.3), "bekaar": (-0.6, -0.1, 0.3), "thak": (-0.4, -0.8, 0.2),
    "thaka": (-0.4, -0.8, 0.2), "pareshan": (-0.6, 0.1, 0.6), "tension": (-0.5, 0.2, 0.7),
    "bore": (-0.4, -0.5, 0), "dukhi": (-0.8, -0.4, 0.2), "gussa": (-0.8, 0.7, 0.6),
    # stress without much valence
    "stressed": (-0.5, 0.3, 0.9), "stress": (-0.4, 0.3, 0.8), "worried": (-0.5, 0.2, 0.8),
    "anxious": (-0.5, 0.4, 0.9), "nervous": (-0.3, 0.4, 0.8), "deadline": (-0.2, 0.3, 0.6),
    "deadlines": (-0.2, 0.3, 0.6), "urgent": (-0.1, 0.5, 0.6), "late": (-0.2, 0.3, 0.4),
    "overwhelmed": (-0.6, 0.2, 0.9), "busy": (-0.1, 0.3, 0.5), "pressure": (-0.4, 0.3, 0.8),
    "hurry": (-0.1, 0.5, 0.5), "panic": (-0.6, 0.7, 0.9), "rush": (-0.1, 0.5, 0.5),
    # Telugu (romanised, as Whisper or typing gives it)
    "bagundi": (0.6, 0.2, 0), "keka": (0.8, 0.6, 0), "adhurs": (0.8, 0.6, 0),
    "santosham": (0.8, 0.3, 0), "baaledu": (-0.5, -0.1, 0.2), "baledu": (-0.5, -0.1, 0.2),
    "chiraku": (-0.6, 0.4, 0.5), "kopam": (-0.8, 0.7, 0.6), "badha": (-0.7, -0.3, 0.3),
    "alasata": (-0.3, -0.8, 0.2), "alasipoyanu": (-0.4, -0.9, 0.3), "bayam": (-0.5, 0.3, 0.8),
    "dobbindi": (-0.6, 0.2, 0.5), "worst-ga": (-0.8, 0.3, 0.4),
    # harsh self-talk / comparison: early signs he's having a rough time
    "behind": (-0.5, -0.2, 0.6), "hopeless": (-0.8, -0.5, 0.5), "worthless": (-0.9, -0.4, 0.4),
    "loser": (-0.8, -0.2, 0.4), "failure": (-0.8, -0.2, 0.5), "useless": (-0.7, -0.2, 0.3),
    "pathetic": (-0.8, 0.0, 0.4), "jealous": (-0.5, 0.3, 0.5),
    # emoji
    "😀": (0.7, 0.5, 0), "😂": (0.6, 0.6, 0), "😍": (0.8, 0.5, 0), "😊": (0.6, 0.1, 0),
    "🔥": (0.6, 0.7, 0), "😢": (-0.7, -0.3, 0.2), "😭": (-0.6, 0.2, 0.4), "😡": (-0.8, 0.7, 0.6),
    "😴": (-0.1, -0.8, 0), "😩": (-0.6, -0.3, 0.6), "😤": (-0.5, 0.6, 0.5),
}

NEGATORS = {"not", "no", "never", "dont", "don't", "isnt", "isn't", "wasnt", "wasn't",
            "nahi", "nahin", "na", "hardly", "barely", "aint", "ain't", "cant", "can't"}
INTENSIFIERS = {"very": 1.5, "so": 1.4, "really": 1.4, "super": 1.6, "extremely": 1.8,
                "too": 1.3, "totally": 1.4, "bahut": 1.5, "bohot": 1.5, "kitna": 1.3,
                "damn": 1.3, "fucking": 1.6, "bloody": 1.4, "chala": 1.5, "mari": 1.3}


@dataclass
class TextMood:
    valence: float = 0.0
    energy: float = 0.0
    stress: float = 0.0
    hits: list[str] = field(default_factory=list)

    @property
    def confident(self) -> bool:
        return bool(self.hits)


def text_mood(text: str) -> TextMood:
    tokens = _TOKEN.findall((text or "").lower())
    v = e = s = 0.0
    weight = 0.0
    hits = []
    for i, tok in enumerate(tokens):
        if tok not in LEXICON:
            continue
        tv, te, ts = LEXICON[tok]
        mult = 1.0
        window = tokens[max(0, i - 3):i]
        if any(w in NEGATORS for w in window):
            # "not happy" is negative; "not stressed" is calm. Flip valence,
            # damp the rest.
            tv, te, ts = -tv * 0.7, te * 0.3, ts * -0.5
        if i > 0 and tokens[i - 1] in INTENSIFIERS:
            mult = INTENSIFIERS[tokens[i - 1]]
        v += tv * mult
        e += te * mult
        s += ts * mult
        weight += 1
        hits.append(tok)
    if text and "!" in text:
        e += 0.2 * min(3, text.count("!"))
    if not weight:
        return TextMood(energy=_clamp(e, -1, 1))
    # Squash sums so several mild words count more than one, but cap at 1.
    return TextMood(valence=_clamp(math.tanh(v / max(1.0, weight ** 0.5)), -1, 1),
                    energy=_clamp(math.tanh(e / max(1.0, weight ** 0.5)), -1, 1),
                    stress=_clamp(math.tanh(max(0.0, s) / max(1.0, weight ** 0.5)), 0, 1),
                    hits=hits)


@dataclass
class VoiceFeatures:
    loudness_db: float      # mean RMS of voiced frames, dBFS
    rate_wps: float         # words per second
    pause_ratio: float      # fraction of the utterance that is silence
    pitch_hz: float         # median fundamental frequency of voiced frames (0 = unknown)
    pitch_var: float        # pitch spread in semitones (flat vs lively)
    duration_s: float

    def as_dict(self) -> dict:
        return {k: round(v, 3) for k, v in asdict(self).items()}


def voice_features(audio: np.ndarray, sample_rate: int, words: int) -> VoiceFeatures | None:
    """Prosody from a mono float32 utterance. None if too short to mean anything."""
    if audio is None:
        return None
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    duration = len(x) / float(sample_rate or 16000)
    if duration < 0.6 or words < 2:
        return None
    x = x[: int(sample_rate * 20)]  # 20 s is plenty
    frame = int(0.04 * sample_rate)
    hop = int(0.02 * sample_rate)
    if len(x) < frame * 3:
        return None
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    gate = max(db.max() - 30.0, -55.0)
    voiced = db > gate
    if voiced.sum() < 3:
        return None
    pause_ratio = 1.0 - float(voiced.mean())
    loudness = float(np.mean(db[voiced]))

    pitches = []
    lo, hi = int(sample_rate / 400), int(sample_rate / 70)  # 70-400 Hz
    for f in frames[voiced][::2][:200]:
        f = f - f.mean()
        ac = np.correlate(f, f, mode="full")[len(f) - 1:]
        if ac[0] <= 0 or hi >= len(ac):
            continue
        seg = ac[lo:hi]
        lag = int(np.argmax(seg)) + lo
        if ac[lag] / ac[0] > 0.45:  # clearly periodic
            pitches.append(sample_rate / lag)
    if len(pitches) >= 3:
        p = np.array(pitches)
        pitch = float(np.median(p))
        pitch_var = float(np.std(12 * np.log2(p / pitch)))
    else:
        pitch, pitch_var = 0.0, 0.0
    speaking_time = max(0.3, duration * (1 - pause_ratio))
    return VoiceFeatures(loudness_db=loudness, rate_wps=words / speaking_time,
                         pause_ratio=pause_ratio, pitch_hz=pitch, pitch_var=pitch_var,
                         duration_s=duration)


def label(valence: float, energy: float, stress: float) -> str:
    """A plain word for the state, used in prompts and summaries."""
    if stress >= 0.55:
        return "stressed"
    if valence <= -0.45 and energy >= 0.3:
        return "frustrated"
    if energy <= -0.6 and valence > -0.65:  # drained more than down
        return "tired"
    if valence <= -0.35:
        return "low"
    if energy <= -0.45:
        return "tired"
    if valence >= 0.45 and energy >= 0.35:
        return "upbeat"
    if valence >= 0.3:
        return "good"
    return "neutral"


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))
