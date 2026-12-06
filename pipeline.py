"""
Pipeline assembly.

One place where every component is constructed and wired, so the local mic
runner and the web server share identical behaviour and there is exactly one
definition of "the system".

Model loading is eager and up front. Lazy loading looks tidy but pushes a
two-second model load into the middle of the user's first sentence, which is
precisely the moment latency is most noticeable.
"""

from __future__ import annotations

import logging
import sys
import time

from agent.agent import Agent
from agent.prompts import build_system_prompt
from agent.state import ConversationState
from brain.knowledge import KnowledgeBase
from brain.profile import Profile
from config import Config, load_config
from insights import InsightEngine
from memory.store import MemoryStore
from processor.input_processor import InputProcessor
from stt.engine import STTEngine
from tools.base import ToolRegistry
from tools.brain import CalculatorTool, DatesTool, KnowledgeTool, ThinkTool
from tools.insights import InsightsTool
from tools.lens import LookTool, RidesTool
from lens import RideStore
from training import TrainingCollector
from tools.memory import MemoryTool, NotesTool, PreferencesTool
from tools.personal_data import LogExpenseTool, PersonalDataTool
from tools.weather import WeatherTool
from tts.engine import TTSEngine
from vad.detector import VADController

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)-22s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    for noisy in ("httpx", "httpcore", "urllib3", "faster_whisper", "anthropic", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class Pipeline:
    """Holds every long-lived component. Construct once, reuse per turn."""

    def __init__(self, config: Config | None = None):
        self.cfg = config or load_config()
        self.vad = VADController(self.cfg.vad, self.cfg.audio.sample_rate)
        self.stt = STTEngine(self.cfg.stt)
        self.processor = InputProcessor(wake_word=self.cfg.assistant.name,
                                        wake_aliases=self.cfg.wake.phrases.split(","))
        self.tts = TTSEngine(self.cfg.tts)
        self.memory = MemoryStore(self.cfg.db_path())
        self.profile = Profile(self.cfg.path(self.cfg.brain.profile_path))
        self.knowledge = KnowledgeBase(self.cfg.path(self.cfg.brain.knowledge_dir))
        self.insights = (InsightEngine(self.cfg.db_path(), self.cfg.assistant.timezone)
                         if self.cfg.brain.insights_enabled else None)
        self.collector = (TrainingCollector(self.cfg.db_path())
                          if self.cfg.brain.training_collect else None)
        self.lens_dir = self.cfg.path(self.cfg.lens.folder)
        self.rides = RideStore(self.cfg.db_path(), self.lens_dir)
        expenses = PersonalDataTool(self.cfg.tools, self.cfg.db_path())
        self.registry = ToolRegistry([
            WeatherTool(self.cfg.tools),
            expenses,
            LogExpenseTool(expenses),
            MemoryTool(self.memory),
            NotesTool(self.memory),
            PreferencesTool(self.memory),
            CalculatorTool(),
            DatesTool(self.cfg.assistant.timezone),
            KnowledgeTool(self.knowledge),
            ThinkTool(self.cfg.llm, self.cfg.brain.reasoning_model, context=self.user_context,
                      max_tokens=self.cfg.brain.reasoning_max_tokens),
            *([InsightsTool(self.insights)] if self.insights else []),
            RidesTool(self.rides, self.cfg.lens),
            LookTool(self.lens_dir, self.cfg.llm, self.cfg.lens.vision_model),
        ])
        self.state = ConversationState()
        self.agent = self.make_agent(self.state, restore=True)

    def system_prompt(self) -> str:
        """Rebuilt every turn: current time, profile, rules, everything remembered."""
        return build_system_prompt(
            self.cfg.assistant, self.cfg.tools,
            self.memory.memories(self.cfg.assistant.memory_in_prompt),
            profile=self.profile.text(), rules=self.memory.rules(),
            insights=self.insights.prompt_block(self.cfg.assistant.address)
            if self.insights else "")

    def user_context(self) -> str:
        """What the deep-reasoning model gets to know about the user."""
        from datetime import datetime
        from zoneinfo import ZoneInfo
        try:
            now = datetime.now(ZoneInfo(self.cfg.assistant.timezone))
        except Exception:
            now = datetime.now()
        parts = [f"Now: {now.strftime('%A %d %B %Y, %I:%M %p')} "
                 f"({self.cfg.assistant.timezone}). Home city: {self.cfg.tools.default_location}."]
        if (p := self.profile.text()):
            parts.append("User profile:\n" + p)
        if (r := self.memory.rules()):
            parts.append("User's standing rules:\n" + "\n".join(f"- {x['rule']}" for x in r))
        if (m := self.memory.memories(self.cfg.assistant.memory_in_prompt)):
            parts.append("Known facts:\n" + "\n".join(f"- {x['fact']}" for x in m))
        if self.insights and (i := self.insights.prompt_block(self.cfg.assistant.address)):
            parts.append(i.strip())
        return "\n\n".join(parts)

    def make_agent(self, state: ConversationState, restore: bool = False) -> Agent:
        """One agent per conversation (the web server makes one per socket);
        all of them share the same memory, notes and tools."""
        agent = Agent(self.cfg.llm, self.registry, state,
                      system_prompt=self.system_prompt, on_turn=self.memory.log_turn)

        def after_reply(user_text, reply):
            # Learning loop: mood/patterns, and fine-tuning data.
            if self.insights:
                self.insights.record(user_text, reply)
            if self.collector:
                self.collector.record(agent.trace(), user_text, reply,
                                      session=agent.state.session_id)
        agent.on_reply = after_reply
        if restore:
            agent.restore(self.memory.recent_turns(self.cfg.assistant.restore_turns))
        return agent

    def warmup(self) -> None:
        t0 = time.perf_counter()
        logger.info("loading models...")
        self.vad.load()
        # A missing cloud key must not stop the server from starting: the page
        # and login still work, and the error says what to set.
        for name, part in (("stt", self.stt), ("tts", self.tts)):
            try:
                part.load()
            except Exception as exc:
                logger.error("%s not ready: %s", name, exc)
        try:
            self.agent.load()
        except Exception as exc:
            logger.error("LLM not ready: %s", exc)
        logger.info("all models ready in %.1fs", time.perf_counter() - t0)

    def transcribe_utterance(self, audio, sample_rate: int = 16000):
        """audio -> (clean_text, "ok") or (None, reason). STT + cleanup only."""
        t_stt = time.perf_counter()
        try:
            transcription = self.stt.transcribe(audio, sample_rate)
        except Exception as exc:
            logger.error("stt error: %s", exc)
            return None, "stt_error"
        processed = self.processor.process(transcription)
        logger.info("latency: stt=%.0fms", (time.perf_counter() - t_stt) * 1000)
        if not processed.should_respond:
            logger.info("input discarded: %s (%r)", processed.reason, processed.raw_text)
            return None, processed.reason
        if self.insights:
            self.insights.observe_voice(audio, sample_rate, transcription)
        return processed.text, "ok"

    def handle_utterance(self, audio, sample_rate: int = 16000):
        """
        audio (float32 16 kHz) -> (spoken_text, transcript) or (None, reason).

        The single place the whole chain runs, so latency instrumentation
        lives here rather than being scattered.
        """
        t_stt = time.perf_counter()
        try:
            transcription = self.stt.transcribe(audio, sample_rate)
        except Exception as exc:
            logger.error("stt error: %s", exc)
            return None, "stt_error"
        stt_ms = (time.perf_counter() - t_stt) * 1000

        processed = self.processor.process(transcription)
        if not processed.should_respond:
            logger.info("input discarded: %s (%r)", processed.reason, processed.raw_text)
            return None, processed.reason
        if self.insights:
            self.insights.observe_voice(audio, sample_rate, transcription)

        t_agent = time.perf_counter()
        reply = self.agent.respond(processed.text)
        agent_ms = (time.perf_counter() - t_agent) * 1000

        logger.info("latency: stt=%.0fms agent=%.0fms tools=%s",
                    stt_ms, agent_ms, reply.tools_used or "none")
        return reply, processed.text
