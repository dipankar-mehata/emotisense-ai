"""Free Open-Source AI conversational companion (Ollama / HF / Pollinations gpt-oss-20b / Local fallback)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from .config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    HF_MODEL,
    HF_TOKEN,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPEN_LLM_ENABLED,
    OPEN_LLM_MODEL,
    OPEN_LLM_URL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)

logger = logging.getLogger("emotisense.conversation")


@dataclass
class ConversationReply:
    reply: str
    provider: str
    detected_emotion: str
    confidence: float


_SYSTEM_PROMPT = (
    "You are EmotiSense AI, a warm, natural, real-time voice-and-video empathetic AI companion. "
    "You receive live emotion telemetry fused from the user's webcam facial expression, "
    "vocal tone/prosody, and spoken conversation, including any recent mood shifts. "
    "Keep your reply concise and natural for spoken voice conversation (2-3 short sentences, no markdown bullets or emojis). "
    "Respond directly to what the user said, subtly reflect awareness of their mood or mood change when relevant, "
    "and keep the conversation engaging with a gentle follow-up."
)


class EmpatheticConversationEngine:
    """Generates real-time empathetic voice-ready replies using free open-source AI models."""

    def __init__(self) -> None:
        self._detected_ollama_model: str | None = OLLAMA_MODEL or None

    async def generate_reply(
        self,
        user_message: str,
        fused_state: dict[str, object],
        history: list[dict[str, str]],
        mood_shift_note: str | None = None,
    ) -> ConversationReply:
        dominant = str(fused_state.get("dominant_emotion", "neutral"))
        confidence = float(fused_state.get("confidence", 0.5))
        modalities = fused_state.get("modalities", {})
        cues = fused_state.get("active_cues", [])

        telemetry = self._build_telemetry_context(
            dominant, confidence, modalities, cues, mood_shift_note
        )

        # 1. Free Local Open-Source AI via Ollama (if running locally with a pulled model)
        ollama_reply = await self._call_ollama(user_message, telemetry, history)
        if ollama_reply:
            return ConversationReply(
                reply=ollama_reply,
                provider=f"ollama:{self._detected_ollama_model}",
                detected_emotion=dominant,
                confidence=confidence,
            )

        # 2. Free Groq / Hugging Face Open-Source Inference Router (if keys configured)
        if GROQ_API_KEY:
            groq_reply = await self._call_openai_endpoint(
                url="https://api.groq.com/openai/v1/chat/completions",
                api_key=GROQ_API_KEY,
                model=GROQ_MODEL,
                user_message=user_message,
                telemetry=telemetry,
                history=history,
            )
            if groq_reply:
                return ConversationReply(
                    reply=groq_reply,
                    provider=f"groq:{GROQ_MODEL}",
                    detected_emotion=dominant,
                    confidence=confidence,
                )

        if HF_TOKEN:
            hf_reply = await self._call_openai_endpoint(
                url="https://router.huggingface.co/v1/chat/completions",
                api_key=HF_TOKEN,
                model=HF_MODEL,
                user_message=user_message,
                telemetry=telemetry,
                history=history,
            )
            if hf_reply:
                return ConversationReply(
                    reply=hf_reply,
                    provider=f"huggingface:{HF_MODEL}",
                    detected_emotion=dominant,
                    confidence=confidence,
                )

        # 3. Optional Public Zero-Key Open-Source Cloud AI (Pollinations gpt-oss-20b)
        if OPEN_LLM_ENABLED:
            free_cloud_reply = await self._call_pollinations(user_message, telemetry, history)
            if free_cloud_reply:
                return ConversationReply(
                    reply=free_cloud_reply,
                    provider=f"open-source:{OPEN_LLM_MODEL}",
                    detected_emotion=dominant,
                    confidence=confidence,
                )

        # 4. Optional user-configured keys
        if GEMINI_API_KEY:
            gem_reply = await self._call_gemini(user_message, telemetry, history)
            if gem_reply:
                return ConversationReply(
                    reply=gem_reply,
                    provider=f"gemini:{GEMINI_MODEL}",
                    detected_emotion=dominant,
                    confidence=confidence,
                )

        if OPENAI_API_KEY:
            oa_reply = await self._call_openai_endpoint(
                url=f"{OPENAI_BASE_URL.rstrip('/')}/chat/completions",
                api_key=OPENAI_API_KEY,
                model=OPENAI_MODEL,
                user_message=user_message,
                telemetry=telemetry,
                history=history,
            )
            if oa_reply:
                return ConversationReply(
                    reply=oa_reply,
                    provider=f"openai:{OPENAI_MODEL}",
                    detected_emotion=dominant,
                    confidence=confidence,
                )

        # 5. Always-available local empathetic engine (offline safety net)
        return ConversationReply(
            reply=self._local_empathetic_reply(user_message, dominant, confidence, modalities, mood_shift_note),
            provider="local-empathetic-engine",
            detected_emotion=dominant,
            confidence=confidence,
        )

    async def generate_mood_checkin(
        self,
        from_emotion: str,
        to_emotion: str,
        fused_state: dict[str, object],
    ) -> ConversationReply:
        """Generate a short proactive observation when the user's mood shifts noticeably."""
        cues = fused_state.get("active_cues", [])
        cue_str = f" ({', '.join(cues[:2])})" if isinstance(cues, list) and cues else ""
        prompt = (
            f"The user has not spoken a new message yet, but their live facial/audio emotion just shifted "
            f"from {from_emotion} to {to_emotion}{cue_str}. "
            f"Give one brief, warm, natural 1-2 sentence check-in noticing this shift."
        )
        return await self.generate_reply(
            prompt, fused_state, history=[], mood_shift_note=f"Mood shifted {from_emotion} -> {to_emotion}"
        )

    @staticmethod
    def _build_telemetry_context(
        dominant: str,
        confidence: float,
        modalities: object,
        cues: object,
        mood_shift_note: str | None = None,
    ) -> str:
        parts = [f"Fused={dominant} ({confidence * 100:.0f}%)"]
        if isinstance(modalities, dict):
            for name in ("video", "audio", "text"):
                m = modalities.get(name, {})
                if isinstance(m, dict) and m.get("active"):
                    parts.append(f"{name}={m.get('dominant', 'neutral')}({float(m.get('confidence', 0))*100:.0f}%)")
        if isinstance(cues, list) and cues:
            parts.append(f"cues=[{', '.join(str(c) for c in cues[:3])}]")
        if mood_shift_note:
            parts.append(mood_shift_note)
        return " | ".join(parts)

    async def _call_ollama(
        self, user_message: str, telemetry: str, history: list[dict[str, str]]
    ) -> str | None:
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                if not self._detected_ollama_model:
                    tags = await client.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags")
                    if tags.status_code != 200:
                        return None
                    models = tags.json().get("models", [])
                    if not models:
                        return None
                    self._detected_ollama_model = str(models[0].get("name", ""))
                if not self._detected_ollama_model:
                    return None

            messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
            for turn in history[-6:]:
                messages.append(
                    {
                        "role": "user" if turn.get("role") == "user" else "assistant",
                        "content": turn.get("text", ""),
                    }
                )
            messages.append(
                {"role": "user", "content": f"[Live Emotion Telemetry: {telemetry}]\n{user_message}"}
            )

            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                    json={"model": self._detected_ollama_model, "messages": messages, "stream": False},
                )
                resp.raise_for_status()
                content = resp.json().get("message", {}).get("content", "")
                return str(content).strip() or None
        except Exception:
            return None

    async def _call_pollinations(
        self, user_message: str, telemetry: str, history: list[dict[str, str]]
    ) -> str | None:
        messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
        for turn in history[-6:]:
            messages.append(
                {
                    "role": "user" if turn.get("role") == "user" else "assistant",
                    "content": turn.get("text", ""),
                }
            )
        messages.append(
            {"role": "user", "content": f"[Live Emotion Telemetry: {telemetry}]\n{user_message}"}
        )
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    OPEN_LLM_URL,
                    json={
                        "model": OPEN_LLM_MODEL,
                        "messages": messages,
                        "temperature": 0.7,
                        "max_tokens": 160,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices", [])
                if choices:
                    text = str(choices[0]["message"]["content"]).strip()
                    return text or None
        except Exception as exc:
            logger.debug("Pollinations free LLM unavailable: %s", exc)
        return None

    async def _call_openai_endpoint(
        self,
        url: str,
        api_key: str,
        model: str,
        user_message: str,
        telemetry: str,
        history: list[dict[str, str]],
    ) -> str | None:
        messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
        for turn in history[-6:]:
            messages.append(
                {
                    "role": "user" if turn.get("role") == "user" else "assistant",
                    "content": turn.get("text", ""),
                }
            )
        messages.append(
            {"role": "user", "content": f"[Live Emotion Telemetry: {telemetry}]\n{user_message}"}
        )
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model, "messages": messages, "temperature": 0.7, "max_tokens": 180},
                )
                resp.raise_for_status()
                choices = resp.json().get("choices", [])
                if choices:
                    return str(choices[0]["message"]["content"]).strip() or None
        except Exception as exc:
            logger.debug("OpenAI-compat endpoint skipped: %s", exc)
        return None

    async def _call_gemini(
        self, user_message: str, telemetry: str, history: list[dict[str, str]]
    ) -> str | None:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        )
        contents = []
        for turn in history[-6:]:
            role = "user" if turn.get("role") == "user" else "model"
            contents.append({"role": role, "parts": [{"text": turn.get("text", "")}]})
        contents.append(
            {"role": "user", "parts": [{"text": f"[Emotion Telemetry: {telemetry}]\n{user_message}"}]}
        )
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    url,
                    json={
                        "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
                        "contents": contents,
                        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 180},
                    },
                )
                resp.raise_for_status()
                candidates = resp.json().get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        return str(parts[0].get("text", "")).strip() or None
        except Exception as exc:
            logger.debug("Gemini fallback skipped: %s", exc)
        return None

    @staticmethod
    def _local_empathetic_reply(
        user_message: str,
        dominant: str,
        confidence: float,
        modalities: object,
        mood_shift_note: str | None = None,
    ) -> str:
        pct = int(round(confidence * 100))
        active_sources = []
        if isinstance(modalities, dict):
            for m in ("video", "audio", "text"):
                if isinstance(modalities.get(m), dict) and modalities[m].get("active"):
                    active_sources.append(m)
        src = " and ".join(active_sources) if active_sources else "voice and conversation"

        if mood_shift_note:
            return (
                f"I just noticed a shift in your mood toward {dominant} at {pct}% confidence through your {src}. "
                "How are you feeling right now?"
            )

        templates = {
            "happy": (
                f"I can hear and see that positive energy right now, detecting happiness at {pct}% confidence from your {src}. "
                "What's putting you in such a good mood?"
            ),
            "sad": (
                f"Your {src} sounds and looks a bit heavy right now, showing sadness around {pct}% confidence. "
                "I'm right here listening—do you want to share what's on your mind?"
            ),
            "angry": (
                f"I'm picking up frustration and tension in your {src} at {pct}% confidence. "
                "Take a breath with me—what happened that felt so frustrating?"
            ),
            "fearful": (
                f"You seem anxious or uneasy right now based on your {src} at {pct}% confidence. "
                "Let's take it one step at a time—what's making you feel stressed?"
            ),
            "surprised": (
                f"Whoa, I just caught a wave of surprise from your {src} at {pct}% confidence! "
                "Did something unexpected just happen?"
            ),
            "disgusted": (
                f"I notice strong discomfort or dislike from your {src} at {pct}% confidence. "
                "What's bothering you right now?"
            ),
            "neutral": (
                f"Your {src} feels calm and steady right now at {pct}% confidence. "
                "Go ahead—talk naturally, smile, or change your tone and watch how fast I adapt!"
            ),
        }
        return templates.get(dominant, templates["neutral"])
