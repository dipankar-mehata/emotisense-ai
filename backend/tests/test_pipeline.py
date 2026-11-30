"""Automated unit & integration tests for EmotiSense AI backend."""

from __future__ import annotations

import base64

import numpy as np
from fastapi.testclient import TestClient

from app.audio_emotion import AudioEmotionAnalyzer
from app.config import EMOTIONS
from app.fusion_engine import MultimodalFusionEngine
from app.main import app
from app.text_emotion import TextEmotionAnalyzer
from app.video_emotion import VideoEmotionAnalyzer


def test_text_emotion_happy_and_negation() -> None:
    analyzer = TextEmotionAnalyzer()
    happy = analyzer.analyze("I am so happy and excited today! This is awesome!")
    assert happy.dominant == "happy"
    assert happy.confidence > 0.5
    assert abs(sum(happy.scores.values()) - 1.0) < 0.01

    negated = analyzer.analyze("I am not happy at all, feeling pretty down.")
    assert negated.dominant == "sad"


def test_audio_emotion_speech_vs_silence() -> None:
    analyzer = AudioEmotionAnalyzer(sample_rate=16000)
    silence = np.zeros(4000, dtype=np.float32)
    sil_res = analyzer.analyze_samples(silence)
    assert sil_res.speech_detected is False
    assert sil_res.confidence == 0.0

    # High-energy harmonic tone at 220 Hz + upper harmonics (simulates bright/aroused speech)
    t = np.linspace(0, 0.35, int(16000 * 0.35), endpoint=False)
    sig = (0.14 * np.sin(2 * np.pi * 220 * t) + 0.08 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    pcm16 = (np.clip(sig, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    b64 = base64.b64encode(pcm16).decode("ascii")
    res = analyzer.analyze_base64_pcm16(b64, sample_rate=16000)
    assert res.speech_detected is True
    assert res.pitch_hz > 150
    assert res.confidence > 0.3
    assert set(res.scores.keys()) == set(EMOTIONS)


def test_video_analyzer_handles_blank_frame() -> None:
    analyzer = VideoEmotionAnalyzer()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    res = analyzer.analyze_bgr_frame(blank)
    assert res.face_detected is False
    assert res.dominant == "neutral"
    assert abs(sum(res.scores.values()) - 1.0) < 0.01


def test_multimodal_fusion_confidence_weighting() -> None:
    fusion = MultimodalFusionEngine(ema_alpha=1.0)  # disable EMA smoothing for exact math check
    fusion.update_modality(
        "video",
        {"happy": 0.85, "sad": 0.02, "angry": 0.02, "surprised": 0.03, "fearful": 0.02, "disgusted": 0.01, "neutral": 0.05},
        confidence=0.90,
        active=True,
    )
    fusion.update_modality(
        "text",
        {"happy": 0.80, "sad": 0.02, "angry": 0.02, "surprised": 0.04, "fearful": 0.02, "disgusted": 0.02, "neutral": 0.08},
        confidence=0.85,
        active=True,
    )
    fused = fusion.fuse()
    assert fused["dominant_emotion"] == "happy"
    assert fused["modalities"]["video"]["active"] is True
    assert fused["modalities"]["audio"]["active"] is False
    assert fused["modality_weights"]["audio"] == 0.0


def test_rest_and_websocket_session() -> None:
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    chat = client.post("/api/chat", json={"message": "I am super excited about my project!"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["text_analysis"]["dominant"] == "happy"
    assert len(body["reply"]) > 10

    with client.websocket_connect("/ws/session") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        ws.send_json({"type": "chat_message", "text": "I feel really anxious about my exams."})
        reply = ws.receive_json()
        assert reply["type"] == "chat_reply"
        assert reply["text_analysis"]["dominant"] == "fearful"
        assert reply["fused_state"]["modalities"]["text"]["active"] is True

        ws.send_json({"type": "calibrate"})
        cal = ws.receive_json()
        assert cal["type"] == "telemetry"
        assert cal["source"] == "calibrate"


def test_mood_shift_event_emitted() -> None:
    fusion = MultimodalFusionEngine(ema_alpha=0.8)
    fusion.update_modality(
        "video",
        {"happy": 0.9, "sad": 0.01, "angry": 0.01, "surprised": 0.02, "fearful": 0.01, "disgusted": 0.01, "neutral": 0.04},
        confidence=0.92,
        active=True,
        cues=["smile widened"],
    )
    fused = fusion.fuse(trigger_source="video")
    assert fused["dominant_emotion"] == "happy"
    assert fused["mood_shift"] is not None
    assert fused["mood_shift"]["from_emotion"] == "neutral"
    assert fused["mood_shift"]["to_emotion"] == "happy"


def test_hindi_and_hinglish_emotion_and_reply() -> None:
    analyzer = TextEmotionAnalyzer()
    hi_happy = analyzer.analyze("मैं आज बहुत खुश हूँ!")
    assert hi_happy.dominant == "happy"
    assert hi_happy.detected_script == "hi"

    hi_neg = analyzer.analyze("मैं खुश नहीं हूँ, बहुत उदास हूँ।")
    assert hi_neg.dominant == "sad"

    hinglish_fear = analyzer.analyze("Exam ko lekar bahut tension aur darr lag raha hai")
    assert hinglish_fear.dominant == "fearful"

    client = TestClient(app)
    res = client.post("/api/chat", json={"message": "नमस्ते! आज मैं बहुत खुश हूँ!", "language": "hi"})
    assert res.status_code == 200
    body = res.json()
    assert body["text_analysis"]["dominant"] == "happy"
    assert any("\u0900" <= ch <= "\u097f" for ch in body["reply"])


def test_built_frontend_served_by_fastapi() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "EmotiSense AI" in resp.text



def test_cpp_engine_fusion_and_features():
    from app.cpp_bridge import (
        compute_image_stats_cpp,
        extract_audio_features_cpp,
        fuse_emotions_cpp,
        get_engine_version,
        is_cpp_available,
    )

    assert is_cpp_available() is True
    assert "C++17" in get_engine_version()

    dom, conf, probs, valence, arousal = fuse_emotions_cpp(
        text_probs={"happy": 0.8, "neutral": 0.2},
        text_weight=1.0,
    )
    assert dom == "happy"
    assert conf > 0.7
    assert valence > 0.0
    assert 0.0 <= arousal <= 1.0
    assert abs(sum(probs.values()) - 1.0) < 1e-6

    rms, zcr = extract_audio_features_cpp([0.5, -0.5, 0.5, -0.5])
    assert abs(rms - 0.5) < 1e-5
    assert zcr > 0.5

    mean, std = compute_image_stats_cpp(bytes([100, 100, 200, 200]))
    assert abs(mean - 150.0) < 1e-5
    assert abs(std - 50.0) < 1e-5


def test_python_web_ui():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    res_get = client.get("/")
    assert res_get.status_code == 200
    assert "EmotiSense AI" in res_get.text
    assert "EmotiSense-C++17" in res_get.text

    res_post = client.post("/", data={"text": "I am so happy and excited today!"})
    assert res_post.status_code == 200
    assert "Dominant Emotion" in res_post.text
    assert "Happy" in res_post.text
