"""FastAPI server for EmotiSense AI (Real-time Video + Audio + Voice Conversation WebSocket)."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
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
from .fusion_engine import MultimodalFusionEngine
from .models_manager import ensure_models
from .text_emotion import TextEmotionAnalyzer
from .video_emotion import VideoEmotionAnalyzer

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
    title="EmotiSense AI — Real-Time Multimodal Voice & Vision Emotion Companion",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[dict[str, str]] = Field(default_factory=list)


class TextAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "video_engine": video_analyzer._engine_name,
        "yunet_loaded": video_analyzer._yunet is not None,
        "emotions": list(EMOTIONS),
        "emotion_meta": EMOTION_META,
        "llm_provider": (
            f"ollama:{conversation_engine._detected_ollama_model}"
            if conversation_engine._detected_ollama_model
            else (
                "groq-open-source"
                if GROQ_API_KEY
                else (
                    "huggingface-open-source"
                    if HF_TOKEN
                    else (
                        "open-source:gpt-oss-20b"
                        if OPEN_LLM_ENABLED
                        else (
                            "gemini"
                            if GEMINI_API_KEY
                            else ("openai-compat" if OPENAI_API_KEY else "local-empathetic-engine")
                        )
                    )
                )
            )
        ),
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


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest) -> dict[str, object]:
    text_res = text_analyzer.analyze(req.message)
    fusion = MultimodalFusionEngine()
    fusion.update_modality(
        "text", text_res.scores, text_res.confidence, active=True, cues=text_res.matched_cues
    )
    fused = fusion.fuse(trigger_source="text")
    reply = await conversation_engine.generate_reply(req.message, fused, req.history)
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
    fusion = MultimodalFusionEngine()
    audio_analyzer = AudioEmotionAnalyzer(sample_rate=16000)
    history: list[dict[str, str]] = []
    last_mood_note: str | None = None
    last_proactive_ts: float = 0.0
    proactive_enabled: bool = True
    baseline_logits: np.ndarray | None = None
    last_raw_logits: list[float] | None = None

    await websocket.send_json(
        {
            "type": "session_ready",
            "video_engine": video_analyzer._engine_name,
            "llm_provider": (
                f"ollama:{conversation_engine._detected_ollama_model}"
                if conversation_engine._detected_ollama_model
                else ("groq-llama" if GROQ_API_KEY else ("hf-qwen" if HF_TOKEN else "local-empathetic-engine"))
            ),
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
                vres = await asyncio.to_thread(
                    video_analyzer.analyze_base64_frame,
                    frame_b64,
                    None if should_calibrate else baseline_logits,
                )
                if vres.raw_logits is not None:
                    last_raw_logits = vres.raw_logits
                    if should_calibrate:
                        baseline_logits = np.array(vres.raw_logits, dtype=np.float32)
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
                            "calibrated": baseline_logits is not None,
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
                        ms["from_emotion"], ms["to_emotion"], fused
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
                tres = text_analyzer.analyze(user_text)
                fusion.update_modality(
                    "text",
                    tres.scores,
                    tres.confidence,
                    active=True,
                    cues=tres.matched_cues,
                )
                fused = fusion.fuse(trigger_source="conversation")
                reply = await conversation_engine.generate_reply(
                    user_text, fused, history, mood_shift_note=last_mood_note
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

            elif msg_type == "calibrate_neutral":
                if last_raw_logits is not None and len(last_raw_logits) == 8:
                    baseline_logits = np.array(last_raw_logits, dtype=np.float32)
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
                if last_raw_logits is not None and len(last_raw_logits) == 8:
                    baseline_logits = np.array(last_raw_logits, dtype=np.float32)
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
                baseline_logits = None
                last_raw_logits = None
                audio_analyzer.reset_baseline()
                history.clear()
                last_mood_note = None
                await websocket.send_json(
                    {"type": "telemetry", "source": "reset", "fused_state": fusion.fuse()}
                )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")


_FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
