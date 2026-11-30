"""FastAPI server for EmotiSense AI (Real-time Video + Audio + Voice Conversation WebSocket & REST)."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from urllib.parse import parse_qs
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .audio_emotion import AudioEmotionAnalyzer
from .config import (
    CORS_ORIGINS,
    EMOTION_META,
    EMOTIONS,
    GEMINI_API_KEY,
    GROQ_API_KEY,
    HF_TOKEN,
    OPEN_LLM_ENABLED,
    OPENAI_API_KEY,
)
from .conversation_engine import EmpatheticConversationEngine
from .cpp_bridge import fuse_emotions_cpp
from .fusion_engine import MultimodalFusionEngine
from .models_manager import ensure_models
from .text_emotion import TextEmotionAnalyzer
from .video_emotion import VideoEmotionAnalyzer, VideoSessionTracker
from .web_ui import render_page

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("emotisense.api")

video_analyzer = VideoEmotionAnalyzer()
text_analyzer = TextEmotionAnalyzer()
conversation_engine = EmpatheticConversationEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    status = await loop.run_in_executor(None, ensure_models, True)
    video_analyzer.reload_models()
    logger.info("Model readiness: %s | Video engine: %s", status, video_analyzer._engine_name)
    yield


app = FastAPI(
    title="EmotiSense — Real-Time Multimodal Voice & Vision Emotion Companion",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ORIGINS != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[dict[str, str]] = Field(default_factory=list)
    language: str = Field(default="en")
    video_scores: dict[str, float] | None = None
    video_confidence: float = 0.0
    audio_scores: dict[str, float] | None = None
    audio_confidence: float = 0.0


class TextAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class FrameAnalyzeRequest(BaseModel):
    data: str = Field(..., min_length=16)


class AudioAnalyzeRequest(BaseModel):
    data: str = Field(..., min_length=4)
    sample_rate: int = 16000


def _active_llm_label() -> str:
    if conversation_engine._detected_ollama_model:
        return f"ollama:{conversation_engine._detected_ollama_model}"
    if GROQ_API_KEY:
        return "groq-open-source"
    if HF_TOKEN:
        return "huggingface-open-source"
    if OPEN_LLM_ENABLED:
        return "open-source:gpt-oss-20b"
    if GEMINI_API_KEY:
        return "gemini"
    if OPENAI_API_KEY:
        return "openai-compat"
    return "local-empathetic-engine"


@app.get("/api/health")
def health() -> dict[str, object]:
    # Lazily ensure ONNX models if lifespan was skipped in serverless environments
    if video_analyzer._fer_session is None or video_analyzer._yunet is None:
        ensure_models(download_if_missing=True)
        video_analyzer.reload_models()
    return {
        "status": "ok",
        "video_engine": video_analyzer._engine_name,
        "yunet_loaded": video_analyzer._yunet is not None,
        "emotions": list(EMOTIONS),
        "emotion_meta": EMOTION_META,
        "llm_provider": _active_llm_label(),
    }


@app.post("/api/analyze/text")
def analyze_text(req: TextAnalyzeRequest) -> dict[str, object]:
    res = text_analyzer.analyze(req.text)
    return {
        "dominant": res.dominant,
        "confidence": res.confidence,
        "scores": res.scores,
        "matched_cues": res.matched_cues,
    }


@app.post("/api/analyze/frame")
async def analyze_frame(req: FrameAnalyzeRequest) -> dict[str, object]:
    if video_analyzer._fer_session is None or video_analyzer._yunet is None:
        await asyncio.to_thread(ensure_models, True)
        video_analyzer.reload_models()
    vres = await asyncio.to_thread(video_analyzer.analyze_base64_frame, req.data)
    return {
        "face_detected": vres.face_detected,
        "bbox": vres.bbox,
        "dominant": vres.dominant,
        "confidence": vres.confidence,
        "scores": vres.scores,
        "inference_ms": vres.inference_ms,
        "engine": vres.engine,
        "smile_ratio": vres.smile_ratio,
        "cue": vres.cue,
    }


@app.post("/api/analyze/audio")
async def analyze_audio(req: AudioAnalyzeRequest) -> dict[str, object]:
    analyzer = AudioEmotionAnalyzer(sample_rate=req.sample_rate)
    ares = await asyncio.to_thread(analyzer.analyze_base64_pcm16, req.data, req.sample_rate)
    return {
        "speech_detected": ares.speech_detected,
        "dominant": ares.dominant,
        "confidence": ares.confidence,
        "scores": ares.scores,
        "rms_energy": ares.rms_energy,
        "pitch_hz": ares.pitch_hz,
        "spectral_centroid_hz": ares.spectral_centroid_hz,
        "zero_crossing_rate": ares.zero_crossing_rate,
        "cue": ares.cue,
        "inference_ms": ares.inference_ms,
    }


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest) -> dict[str, object]:
    text_res = text_analyzer.analyze(req.message)
    fusion = MultimodalFusionEngine()
    if req.video_scores and req.video_confidence > 0.05:
        fusion.update_modality("video", req.video_scores, req.video_confidence, active=True)
    if req.audio_scores and req.audio_confidence > 0.05:
        fusion.update_modality("audio", req.audio_scores, req.audio_confidence, active=True)
    fusion.update_modality(
        "text", text_res.scores, text_res.confidence, active=True, cues=text_res.matched_cues
    )
    fused = fusion.fuse(trigger_source="text")
    reply = await conversation_engine.generate_reply(
        req.message, fused, req.history, language=req.language
    )
    return {
        "reply": reply.reply,
        "provider": reply.provider,
        "fused_state": fused,
        "text_analysis": {
            "dominant": text_res.dominant,
            "confidence": text_res.confidence,
            "matched_cues": text_res.matched_cues,
        },
    }


@app.websocket("/ws/session")
async def websocket_session(websocket: WebSocket) -> None:
    """Bi-directional real-time WebSocket for video, audio, mood shifts, and live voice chat."""
    await websocket.accept()
    if video_analyzer._fer_session is None or video_analyzer._yunet is None:
        await asyncio.to_thread(ensure_models, True)
        video_analyzer.reload_models()

    fusion = MultimodalFusionEngine()
    audio_analyzer = AudioEmotionAnalyzer(sample_rate=16000)
    video_tracker = VideoSessionTracker()
    history: list[dict[str, str]] = []
    last_mood_note: str | None = None
    last_proactive_ts: float = 0.0
    proactive_enabled: bool = True
    session_language: str = "en"
    last_raw_logits: list[float] | None = None
    last_smile_ratio: float = 0.0
    last_mouth_lift: float = 0.0

    await websocket.send_json(
        {
            "type": "session_ready",
            "video_engine": video_analyzer._engine_name,
            "llm_provider": _active_llm_label(),
            "emotions": list(EMOTIONS),
            "fused_state": fusion.fuse(),
        }
    )

    try:
        while True:
            payload = await websocket.receive_json()
            msg_type = payload.get("type")

            if msg_type == "video_frame":
                frame_b64 = str(payload.get("data", ""))
                should_calibrate = bool(payload.get("calibrate", False))
                if should_calibrate:
                    video_tracker.start_calibration(frames=5)

                vres = await asyncio.to_thread(
                    video_analyzer.analyze_base64_frame,
                    frame_b64,
                    None,
                    video_tracker,
                )
                if vres.raw_logits is not None:
                    last_raw_logits = vres.raw_logits
                    last_smile_ratio = vres.smile_ratio
                    last_mouth_lift = vres.mouth_lift
                    if video_tracker.calib_remaining > 0:
                        video_tracker.push_calibration_sample(
                            vres.raw_logits, vres.smile_ratio, vres.mouth_lift
                        )

                cues = [vres.cue] if vres.cue else []
                fusion.update_modality(
                    "video",
                    vres.scores,
                    vres.confidence,
                    active=vres.face_detected,
                    cues=cues,
                )
                fused = fusion.fuse(trigger_source="video")
                if fused.get("mood_shift"):
                    ms = fused["mood_shift"]
                    last_mood_note = f"Recent mood shift: {ms['from_emotion']} -> {ms['to_emotion']}"

                await websocket.send_json(
                    {
                        "type": "telemetry",
                        "source": "video",
                        "video": {
                            "face_detected": vres.face_detected,
                            "bbox": vres.bbox,
                            "dominant": vres.dominant,
                            "confidence": vres.confidence,
                            "inference_ms": vres.inference_ms,
                            "engine": vres.engine,
                            "smile_ratio": vres.smile_ratio,
                            "cue": vres.cue,
                            "calibrated": video_tracker.baseline_logits is not None,
                        },
                        "fused_state": fused,
                    }
                )

                now_ts = asyncio.get_running_loop().time()
                if (
                    proactive_enabled
                    and fused.get("mood_shift")
                    and (now_ts - last_proactive_ts) > 18.0
                    and fused["mood_shift"]["to_emotion"] != "neutral"
                    and fused["mood_shift"]["confidence"] >= 0.55
                ):
                    last_proactive_ts = now_ts
                    ms = fused["mood_shift"]
                    proactive = await conversation_engine.generate_mood_checkin(
                        ms["from_emotion"], ms["to_emotion"], fused, language=session_language
                    )
                    history.append({"role": "assistant", "text": proactive.reply})
                    await websocket.send_json(
                        {
                            "type": "proactive_reply",
                            "reply": proactive.reply,
                            "provider": proactive.provider,
                            "mood_shift": ms,
                            "fused_state": fused,
                        }
                    )

            elif msg_type == "audio_chunk":
                pcm_b64 = str(payload.get("data", ""))
                sr = int(payload.get("sample_rate", 16000))
                ares = await asyncio.to_thread(audio_analyzer.analyze_base64_pcm16, pcm_b64, sr)
                if ares.speech_detected:
                    acues = [ares.cue] if ares.cue else []
                    fusion.update_modality(
                        "audio", ares.scores, ares.confidence, active=True, cues=acues
                    )
                fused = fusion.fuse(trigger_source="audio")
                if fused.get("mood_shift"):
                    ms = fused["mood_shift"]
                    last_mood_note = f"Recent mood shift: {ms['from_emotion']} -> {ms['to_emotion']}"

                await websocket.send_json(
                    {
                        "type": "telemetry",
                        "source": "audio",
                        "audio": {
                            "speech_detected": ares.speech_detected,
                            "dominant": ares.dominant,
                            "confidence": ares.confidence,
                            "rms_energy": ares.rms_energy,
                            "pitch_hz": ares.pitch_hz,
                            "spectral_centroid_hz": ares.spectral_centroid_hz,
                            "zero_crossing_rate": ares.zero_crossing_rate,
                            "pitch_delta_hz": ares.pitch_delta_hz,
                            "energy_delta_pct": ares.energy_delta_pct,
                            "cue": ares.cue,
                            "inference_ms": ares.inference_ms,
                        },
                        "fused_state": fused,
                    }
                )

            elif msg_type == "chat_message":
                user_text = str(payload.get("text", "")).strip()
                if not user_text:
                    continue
                msg_lang = str(payload.get("language", session_language))
                if msg_lang in {"en", "hi"}:
                    session_language = msg_lang
                tres = text_analyzer.analyze(user_text)
                if tres.detected_script == "hi":
                    session_language = "hi"
                fusion.update_modality(
                    "text",
                    tres.scores,
                    tres.confidence,
                    active=True,
                    cues=tres.matched_cues,
                )
                fused = fusion.fuse(trigger_source="conversation")
                reply = await conversation_engine.generate_reply(
                    user_text,
                    fused,
                    history,
                    mood_shift_note=last_mood_note,
                    language=session_language,
                )
                last_mood_note = None
                last_proactive_ts = asyncio.get_running_loop().time()

                history.append({"role": "user", "text": user_text})
                history.append({"role": "assistant", "text": reply.reply})
                if len(history) > 16:
                    history = history[-16:]

                await websocket.send_json(
                    {
                        "type": "chat_reply",
                        "user_text": user_text,
                        "reply": reply.reply,
                        "provider": reply.provider,
                        "text_analysis": {
                            "dominant": tres.dominant,
                            "confidence": tres.confidence,
                            "matched_cues": tres.matched_cues,
                        },
                        "fused_state": fused,
                    }
                )

            elif msg_type == "set_proactive":
                proactive_enabled = bool(payload.get("enabled", True))

            elif msg_type == "set_language":
                lang = str(payload.get("language", "en")).lower()
                if lang in {"en", "hi"}:
                    session_language = lang

            elif msg_type == "calibrate_neutral":
                if last_raw_logits is not None and len(last_raw_logits) == 8:
                    video_tracker.start_calibration(frames=5)
                    video_tracker.push_calibration_sample(
                        last_raw_logits, last_smile_ratio, last_mouth_lift
                    )
                    audio_analyzer.reset_baseline()
                    await websocket.send_json(
                        {
                            "type": "calibrated",
                            "calibrated": True,
                            "message": "Neutral face & voice baseline calibrated!",
                        }
                    )
                else:
                    await websocket.send_json(
                        {
                            "type": "calibrated",
                            "calibrated": False,
                            "message": "Look at the camera first so a face frame can be calibrated.",
                        }
                    )

            elif msg_type == "calibrate":
                video_tracker.start_calibration(frames=5)
                if last_raw_logits is not None and len(last_raw_logits) == 8:
                    video_tracker.push_calibration_sample(
                        last_raw_logits, last_smile_ratio, last_mouth_lift
                    )
                audio_analyzer.reset_baseline()
                await websocket.send_json(
                    {
                        "type": "telemetry",
                        "source": "calibrate",
                        "fused_state": fusion.fuse(trigger_source="calibrate"),
                    }
                )

            elif msg_type == "reset":
                fusion.reset()
                video_tracker.reset()
                last_raw_logits = None
                audio_analyzer.reset_baseline()
                history.clear()
                last_mood_note = None
                await websocket.send_json(
                    {"type": "telemetry", "source": "reset", "fused_state": fusion.fuse()}
                )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")


@app.get("/", response_class=HTMLResponse)
def index_get() -> HTMLResponse:
    return HTMLResponse(content=render_page())


@app.post("/", response_class=HTMLResponse)
async def index_post(request: Request) -> HTMLResponse:
    raw_body = (await request.body()).decode("utf-8", errors="replace")
    parsed = parse_qs(raw_body)
    text = (parsed.get("text", [""])[0] or "").strip()
    if not text:
        return HTMLResponse(content=render_page())
    analysis = text_analyzer.analyze(text)
    dom, conf, probs, valence, arousal = fuse_emotions_cpp(
        text_probs=analysis.scores,
        text_weight=1.0,
    )
    reply_text = await conversation_engine.generate_reply(
        user_message=text,
        fused_state={
            "dominant_emotion": dom,
            "confidence": conf,
            "scores": probs,
            "valence": valence,
            "arousal": arousal,
        },
        history=[],
        language="en",
    )
    return HTMLResponse(
        content=render_page(
            input_text=text,
            dominant_emotion=dom,
            confidence=conf,
            probs=probs,
            valence=valence,
            arousal=arousal,
            reply_text=reply_text.reply,
        )
    )
