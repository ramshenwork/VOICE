"""
Web runtime -- the same pipeline, driven by a browser instead of a local mic.

This exists because a server has no microphone and no speakers. The browser
becomes the audio device:

    browser mic -> resample to 16 kHz -> PCM16 -> WebSocket
        -> [ VAD -> STT -> agent -> tools -> TTS ] on the server
        -> WAV bytes -> WebSocket -> browser <audio>

Every connection gets its own VADController and ConversationState, because
both are stateful per speaker. The heavy models (Whisper, Kokoro, the tool
registry) are shared across connections -- they are stateless per call and
loading a copy per user would exhaust memory immediately.

Concurrency: STT and TTS are blocking CPU work. Running them directly in the
async handler would freeze every other connection, so they are dispatched to a
thread pool via run_in_executor.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import struct
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from agent.agent import AgentReply
from agent.state import ConversationState
from audio.output import pcm16_to_float
from config import load_config
from pipeline import Pipeline, setup_logging
from lens.live import LiveRide
from lens.rides import RideStore
from server.auth import COOKIE, Auth
from vad.detector import VADController, VADEvent

logger = logging.getLogger("server")

cfg = load_config()
setup_logging(cfg.log_level)

app = FastAPI(title="Local Voice Agent", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cfg.server.cors_origins.split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
pipeline: Pipeline | None = None

auth = Auth(password_hash=cfg.server.web_password_hash, password=cfg.server.web_password,
            secret=cfg.server.session_secret,
            secret_file=cfg.db_path().parent / "session_key",
            session_days=cfg.server.session_days)

LENS_DIR = cfg.path(cfg.lens.folder)
ride_store = RideStore(cfg.db_path(), LENS_DIR)

# Reachable without logging in. Everything else needs a session.
PUBLIC = {"/login", "/api/login", "/health", "/favicon.ico"}


def client_ip(request) -> str:
    """For lockouts. Behind a proxy (Render etc.) the real client is the last
    address the proxy appended; anything before it is client-controlled."""
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[-1].strip()
    return request.client.host if request.client else ""


def direct_host(request) -> str:
    """The connecting address, but only if no proxy sits in between: a proxied
    request must never pass as 'from this machine'."""
    if request.headers.get("x-forwarded-for") or request.headers.get("forwarded"):
        return ""
    return request.client.host if request.client else ""


def same_origin(request) -> bool:
    origin = request.headers.get("origin")
    if not origin:
        return True  # same-origin GETs and non-browser clients send none
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    return origin.split("://", 1)[-1].rstrip("/") == host


def is_https(request) -> bool:
    return (request.url.scheme == "https"
            or request.headers.get("x-forwarded-proto", "").split(",")[0].strip() == "https")


def authorised(request) -> bool:
    return auth.allowed(request.cookies.get(COOKIE), direct_host(request))


@app.middleware("http")
async def guard(request: Request, call_next):
    path = request.url.path
    if request.method not in ("GET", "HEAD", "OPTIONS") and not same_origin(request):
        return JSONResponse({"error": "cross-site request refused"}, status_code=403)
    if path not in PUBLIC and not authorised(request):
        if path.startswith("/api/"):
            return JSONResponse({"error": "login required"}, status_code=401)
        return RedirectResponse("/login", status_code=303)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if path.startswith("/api/") or path == "/":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.on_event("startup")
async def startup() -> None:
    global pipeline
    pipeline = Pipeline(cfg)
    await asyncio.get_running_loop().run_in_executor(None, pipeline.warmup)
    if not auth.enabled:
        logger.warning("no WEB_PASSWORD_HASH set: the web page only works from this machine "
                       "(localhost). Run `python -m server.auth` to set a password.")
    logger.info("server ready on %s:%d", cfg.server.host, cfg.server.port)


# --------------------------------------------------------------------------
# WAV encoding -- browsers will not play raw PCM
# --------------------------------------------------------------------------
def to_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(pcm)))
    buf.write(b"WAVEfmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(pcm)))
    buf.write(pcm)
    return buf.getvalue()


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/login")
async def login_page(request: Request):
    if auth.enabled and authorised(request):
        return RedirectResponse("/", status_code=303)
    return FileResponse(WEB_DIR / "login.html")


class LoginRequest(BaseModel):
    password: str


@app.post("/api/login")
async def login(req: LoginRequest, request: Request):
    ip = client_ip(request)
    if not auth.enabled:
        return JSONResponse({"error": "no password set on the server; run "
                                      "python -m server.auth"}, status_code=503)
    if auth.locked(ip):
        return JSONResponse({"error": "too many tries; wait 15 minutes"}, status_code=429)
    ok = await asyncio.get_running_loop().run_in_executor(
        None, auth.check_login, ip, req.password[:256])
    if not ok:
        logger.warning("failed login from %s", ip)
        await asyncio.sleep(1.0)  # makes guessing slow
        return JSONResponse({"error": "wrong password"}, status_code=401)
    logger.info("login from %s", ip)
    resp = JSONResponse({"ok": True})
    resp.set_cookie(COOKIE, auth.issue(), max_age=auth.session_s, httponly=True,
                    samesite="strict", secure=is_https(request), path="/")
    return resp


@app.post("/api/logout")
async def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp


@app.get("/api/me")
async def me():
    return {"authenticated": True, "login_enabled": auth.enabled}


@app.get("/health")
async def health(request: Request):
    if not authorised(request):  # strangers learn only that it's up
        return {"status": "ok" if pipeline else "starting"}
    return {
        "status": "ok" if pipeline else "starting",
        "stt": pipeline.cfg.stt.model if pipeline else None,
        "tts": pipeline.tts.backend if pipeline else None,
        "llm": f"{cfg.llm.provider}/{cfg.llm.model}",
        "tools": pipeline.registry.names() if pipeline else [],
    }


class ChatRequest(BaseModel):
    text: str
    speak: bool = False


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Typed input. Useful for testing the agent without a microphone."""
    if pipeline is None:
        return JSONResponse({"error": "still starting"}, status_code=503)
    loop = asyncio.get_running_loop()
    reply = await loop.run_in_executor(None, pipeline.agent.respond, req.text)
    out = {"text": reply.text, "tools_used": reply.tools_used,
           "latency_s": round(reply.latency_s, 2), "error": reply.error}
    if req.speak:
        audio = await loop.run_in_executor(None, pipeline.tts.synthesize, reply.text)
        import base64
        out["audio_wav_b64"] = base64.b64encode(
            to_wav(audio, pipeline.tts.sample_rate)).decode()
    return out


@app.post("/api/reset")
async def reset():
    if pipeline:
        pipeline.agent.reset()
    return {"status": "ok"}


# --------------------------------------------------------------------------
# WebSocket voice loop
# --------------------------------------------------------------------------
@app.websocket("/ws")
async def ws_voice(ws: WebSocket):
    # Middleware doesn't cover websockets, so the same checks run here, plus
    # an Origin check so another website can't open a socket with your cookie.
    if not same_origin(ws) or not auth.allowed(ws.cookies.get(COOKIE), direct_host(ws)):
        await ws.close(code=4401)
        return
    await ws.accept()
    if pipeline is None:
        await ws.close(code=1013)
        return

    loop = asyncio.get_running_loop()
    # Per-connection state. Models are shared; state is not.
    vad = VADController(cfg.vad, cfg.audio.sample_rate, model=pipeline.vad.model.for_connection())
    state = ConversationState()
    agent = pipeline.make_agent(state)
    agent.load()

    await ws.send_json({"type": "ready", "tts_backend": pipeline.tts.backend})
    logger.info("ws connected")

    try:
        while True:
            message = await ws.receive()

            if "text" in message and message["text"]:
                cmd = json.loads(message["text"])
                if cmd.get("type") == "reset":
                    state.reset()
                    vad.reset()
                    await ws.send_json({"type": "reset_ok"})
                continue

            if "bytes" not in message or message["bytes"] is None:
                continue

            audio = pcm16_to_float(message["bytes"])

            for result in vad.process(audio):
                if result.event is VADEvent.SPEECH_STARTED:
                    await ws.send_json({"type": "speech_started"})

                elif result.event is VADEvent.SPEECH_ENDED and result.segment is not None:
                    await ws.send_json({"type": "speech_ended",
                                        "duration_s": round(result.segment_duration_s, 2)})

                    transcription = await loop.run_in_executor(
                        None, pipeline.stt.transcribe, result.segment, cfg.audio.sample_rate)
                    processed = pipeline.processor.process(transcription)

                    if not processed.should_respond:
                        await ws.send_json({"type": "discarded", "reason": processed.reason})
                        continue

                    await ws.send_json({"type": "transcript", "text": processed.text})

                    # Stream: each sentence is synthesised and sent the moment the
                    # model finishes writing it, so playback starts early.
                    gen = agent.respond_stream(processed.text)
                    reply = None
                    while True:
                        item = await loop.run_in_executor(None, next, gen, None)
                        if item is None:
                            break
                        if isinstance(item, AgentReply):
                            reply = item
                            continue
                        audio_out = await loop.run_in_executor(
                            None, pipeline.tts.synthesize, item)
                        if audio_out.size:
                            await ws.send_bytes(to_wav(audio_out, pipeline.tts.sample_rate))
                    if reply is not None:
                        await ws.send_json({"type": "reply", "text": reply.text,
                                            "tools_used": reply.tools_used,
                                            "latency_s": round(reply.latency_s, 2)})
                    await ws.send_json({"type": "audio_done"})

    except WebSocketDisconnect:
        logger.info("ws disconnected")
    except Exception as exc:
        logger.exception("ws error")
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass


# --------------------------------------------------------------------------
# Ride lens: phone (or helmet cam) streams frames, GPS and motion sensors
# --------------------------------------------------------------------------
@app.get("/lens")
async def lens_page():
    return FileResponse(WEB_DIR / "lens.html")


@app.get("/api/rides")
async def list_rides():
    from tools.lens import _brief
    return {"rides": [{**_brief(r), "summary": {k: v for k, v in r["summary"].items()
                                                 if k != "launch_list"}}
                      for r in ride_store.rides(30)]}


@app.websocket("/ws/lens")
async def ws_lens(ws: WebSocket):
    if not same_origin(ws) or not auth.allowed(ws.cookies.get(COOKIE), direct_host(ws)):
        await ws.close(code=4401)
        return
    await ws.accept()
    loop = asyncio.get_running_loop()
    live = LiveRide(ride_store, LENS_DIR, cfg.lens.frame_every_s, cfg.lens.max_frames_per_ride)
    logger.info("lens connected")
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes"):
                await loop.run_in_executor(None, live.handle_frame, message["bytes"])
                continue
            if message.get("text"):
                try:
                    msg = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                reply = await loop.run_in_executor(None, live.handle_text, msg)
                if reply:
                    await ws.send_json(reply)
    except WebSocketDisconnect:
        pass
    finally:
        if live.ride_id is not None:  # phone dropped mid-ride: keep what we have
            await loop.run_in_executor(None, live.stop)
        logger.info("lens disconnected")


def _sentences(pl: Pipeline, text: str) -> list[str]:
    from tts.engine import split_for_speech
    return split_for_speech(text)


def run() -> None:
    import uvicorn
    uvicorn.run("server.app:app", host=cfg.server.host, port=cfg.server.port, log_level="info")


if __name__ == "__main__":
    run()
