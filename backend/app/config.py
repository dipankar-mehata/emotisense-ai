"""Configuration and canonical emotion definitions for EmotiSense AI."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_MODELS_DIR = BASE_DIR / "models"


def _resolve_models_dir() -> Path:
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        tmp_dir = Path("/tmp/emotisense_models")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir
    try:
        _DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        return _DEFAULT_MODELS_DIR
    except OSError:
        tmp_dir = Path("/tmp/emotisense_models")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir


MODELS_DIR = _resolve_models_dir()

EMOTIONS: tuple[str, ...] = (
    "happy",
    "sad",
    "angry",
    "surprised",
    "fearful",
    "disgusted",
    "neutral",
)

EMOTION_META: dict[str, dict[str, str]] = {
    "happy": {"emoji": "😊", "color": "#22c55e", "label": "Happy"},
    "sad": {"emoji": "😢", "color": "#3b82f6", "label": "Sad"},
    "angry": {"emoji": "😠", "color": "#ef4444", "label": "Angry"},
    "surprised": {"emoji": "😲", "color": "#f59e0b", "label": "Surprised"},
    "fearful": {"emoji": "😨", "color": "#a855f7", "label": "Fearful"},
    "disgusted": {"emoji": "🤢", "color": "#84cc16", "label": "Disgusted"},
    "neutral": {"emoji": "😐", "color": "#94a3b8", "label": "Neutral"},
}

# Free Open-Source AI Providers
# 1) Local Ollama (100% free & offline open-source models: llama3.2, qwen2.5, mistral, gemma2)
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "").strip()

# 2) Free Groq Open-Source Llama/Mixtral API (free tier, ultra-fast <300ms for voice chat)
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()

# 3) Free Hugging Face Open-Source Inference Router (Qwen2.5 / Llama-3.2)
HF_TOKEN: str = os.getenv("HF_TOKEN", "").strip()
HF_MODEL: str = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip()

# 4) Optional Public Pollinations Open-Source endpoint (opt-in if fast enough on your network)
OPEN_LLM_ENABLED: bool = os.getenv("OPEN_LLM_ENABLED", "false").lower() in {"1", "true", "yes"}
OPEN_LLM_URL: str = os.getenv("OPEN_LLM_URL", "https://text.pollinations.ai/openai").strip()
OPEN_LLM_MODEL: str = os.getenv("OPEN_LLM_MODEL", "gpt-oss-20b").strip()

# 5) Optional Gemini / OpenAI-compatible fallback
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "*",
    ).split(",")
    if origin.strip()
]

FERPLUS_MODEL_URL: str = (
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
    "emotion_ferplus/model/emotion-ferplus-8.onnx"
)
FERPLUS_MODEL_PATH: Path = MODELS_DIR / "emotion-ferplus-8.onnx"

YUNET_MODEL_URL: str = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_MODEL_PATH: Path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


def uniform_distribution() -> dict[str, float]:
    """Return a baseline neutral-tilted distribution when no signal is present."""
    return {
        "happy": 0.05,
        "sad": 0.05,
        "angry": 0.05,
        "surprised": 0.05,
        "fearful": 0.05,
        "disgusted": 0.05,
        "neutral": 0.70,
    }
