"""Empathetic conversational companion (Ollama / Groq / HF / Open-LLM / Humane local engine)."""

from __future__ import annotations

import logging
import random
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
    "You are EmotiSense, a warm, thoughtful, human-like companion who listens carefully. "
    "You receive subtle background context about the user's facial expression, vocal tone, and words. "
    "Respond naturally in 2 to 3 short spoken sentences—like an attentive friend, never like a sensor or clinical report. "
    "Never mention percentages, confidence scores, algorithms, or internal telemetry unless the user directly asks how you work or how they look. "
    "Avoid markdown, bullet points, or emojis. Acknowledge what they shared first, gently attune to how they seem to feel, and offer a natural follow-up."
)

_EMOTION_HI: dict[str, str] = {
    "happy": "खुश",
    "sad": "उदास",
    "angry": "नाराज़ या तनाव में",
    "surprised": "हैरान",
    "fearful": "चिंतित",
    "disgusted": "असहज",
    "neutral": "शांत",
}


class EmpatheticConversationEngine:
    """Generates natural, humane voice-ready replies using open-source LLMs or local empathy."""

    def __init__(self) -> None:
        self._detected_ollama_model: str | None = OLLAMA_MODEL or None

    async def generate_reply(
        self,
        user_message: str,
        fused_state: dict[str, object],
        history: list[dict[str, str]],
        mood_shift_note: str | None = None,
        language: str = "en",
    ) -> ConversationReply:
        dominant = str(fused_state.get("dominant_emotion", "neutral"))
        confidence = float(fused_state.get("confidence", 0.5))
        modalities = fused_state.get("modalities", {})
        cues = fused_state.get("active_cues", [])

        if any("\u0900" <= ch <= "\u097f" for ch in user_message):
            language = "hi"

        lang_instruction = (
            " | Reply strictly in natural, warm conversational Hindi (Devanagari script) suitable for spoken voice."
            if language == "hi"
            else ""
        )
        telemetry = self._build_telemetry_context(
            dominant, confidence, modalities, cues, mood_shift_note
        ) + lang_instruction

        ollama_reply = await self._call_ollama(user_message, telemetry, history)
        if ollama_reply:
            return ConversationReply(
                reply=ollama_reply,
                provider=f"ollama:{self._detected_ollama_model}",
                detected_emotion=dominant,
                confidence=confidence,
            )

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

        if OPEN_LLM_ENABLED:
            free_cloud_reply = await self._call_pollinations(user_message, telemetry, history)
            if free_cloud_reply:
                return ConversationReply(
                    reply=free_cloud_reply,
                    provider=f"open-source:{OPEN_LLM_MODEL}",
                    detected_emotion=dominant,
                    confidence=confidence,
                )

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

        reply_text = (
            self._hindi_empathetic_reply(
                user_message, dominant, confidence, modalities, mood_shift_note, history
            )
            if language == "hi"
            else self._local_empathetic_reply(
                user_message, dominant, confidence, modalities, mood_shift_note, history
            )
        )
        return ConversationReply(
            reply=reply_text,
            provider="local-empathetic-engine",
            detected_emotion=dominant,
            confidence=confidence,
        )

    async def generate_mood_checkin(
        self,
        from_emotion: str,
        to_emotion: str,
        fused_state: dict[str, object],
        language: str = "en",
    ) -> ConversationReply:
        """Generate a gentle, natural check-in when the user's mood shifts noticeably."""
        cues = fused_state.get("active_cues", [])
        cue_str = f" ({', '.join(cues[:2])})" if isinstance(cues, list) and cues else ""
        has_external_llm = bool(
            self._detected_ollama_model or GROQ_API_KEY or HF_TOKEN or OPEN_LLM_ENABLED or GEMINI_API_KEY or OPENAI_API_KEY
        )
        if has_external_llm:
            prompt = (
                f"The user has been quiet, and their expression or tone gently shifted "
                f"from {from_emotion} toward {to_emotion}{cue_str}. "
                f"Say one brief, warm, natural sentence checking in without mentioning sensors or numbers."
            )
            return await self.generate_reply(
                prompt,
                fused_state,
                history=[],
                mood_shift_note=f"Shifted {from_emotion} -> {to_emotion}",
                language=language,
            )

        confidence = float(fused_state.get("confidence", 0.5))
        if language == "hi":
            to_hi = _EMOTION_HI.get(to_emotion, to_emotion)
            checkin_hi = {
                "happy": "अरे वाह, अभी आपके चेहरे पर हल्की सी मुस्कान आई! कोई अच्छी बात याद आ गई क्या?",
                "sad": "आप अचानक थोड़े चुप और उदास से लगे। सब ठीक तो है न?",
                "angry": "लगता है किसी बात से थोड़ा तनाव बढ़ गया है। आराम से एक गहरी सांस लीजिए, क्या हुआ?",
                "surprised": "अरे, आप अचानक काफी चौंक गए! कुछ अनपेक्षित हुआ क्या?",
                "fearful": "अभी आप थोड़े परेशान या चिंतित लग रहे हैं। किस बात की टेंशन है?",
                "disgusted": "लगता है कुछ अभी आपको बिल्कुल रास नहीं आया। सब ठीक है?",
                "neutral": f"अब आप पहले से काफी शांत और सहज लग रहे हैं ({to_hi})।",
            }
            return ConversationReply(
                reply=checkin_hi.get(to_emotion, "सब ठीक है न? आपका मूड अभी थोड़ा बदला हुआ लगा।"),
                provider="local-empathetic-engine",
                detected_emotion=to_emotion,
                confidence=confidence,
            )

        checkin_map = {
            "happy": "You just lit up with a smile. Did something good cross your mind?",
            "sad": "You went a little quiet just now and seemed a bit down. Is everything okay?",
            "angry": "It seems like something just frustrated you. Take a breath, want to talk about it?",
            "surprised": "Whoa, you looked genuinely surprised just then. Did something unexpected happen?",
            "fearful": "You look a little tense or worried all of a sudden. What's on your mind?",
            "disgusted": "Something seemed to rub you the wrong way just now. Everything alright?",
            "neutral": "You look noticeably more settled and at ease now.",
        }
        return ConversationReply(
            reply=checkin_map.get(to_emotion, "Just checking in, how are you feeling right now?"),
            provider="local-empathetic-engine",
            detected_emotion=to_emotion,
            confidence=confidence,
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
                {"role": "user", "content": f"[Background mood context: {telemetry}]\n{user_message}"}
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
            {"role": "user", "content": f"[Background mood context: {telemetry}]\n{user_message}"}
        )
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    OPEN_LLM_URL,
                    json={
                        "model": OPEN_LLM_MODEL,
                        "messages": messages,
                        "temperature": 0.72,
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
            {"role": "user", "content": f"[Background mood context: {telemetry}]\n{user_message}"}
        )
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model, "messages": messages, "temperature": 0.72, "max_tokens": 180},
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
            {"role": "user", "parts": [{"text": f"[Background mood context: {telemetry}]\n{user_message}"}]}
        )
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    url,
                    json={
                        "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
                        "contents": contents,
                        "generationConfig": {"temperature": 0.72, "maxOutputTokens": 180},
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
        history: list[dict[str, str]] | None = None,
    ) -> str:
        msg = user_message.lower().strip()
        pct = int(round(confidence * 100))

        mod_summary: list[str] = []
        video_dom = None
        audio_dom = None
        text_dom = None
        if isinstance(modalities, dict):
            for m in ("video", "audio", "text"):
                info = modalities.get(m, {})
                if isinstance(info, dict) and info.get("active"):
                    dom_m = str(info.get("dominant", "neutral"))
                    conf_m = int(round(float(info.get("confidence", 0)) * 100))
                    mod_summary.append(f"{m}: {dom_m} ({conf_m}%)")
                    if m == "video":
                        video_dom = dom_m
                    elif m == "audio":
                        audio_dom = dom_m
                    elif m == "text":
                        text_dom = dom_m

        # Direct questions about current reading or technical architecture
        if any(k in msg for k in ("how am i looking", "how do i look", "how am i", "what emotion", "how do i sound", "my mood")):
            breakdown = ", ".join(mod_summary) if mod_summary else f"overall {dominant}"
            return (
                f"Right now you come across as {dominant} ({pct}% certainty — {breakdown}). "
                "Try smiling, changing your tone, or talking about something on your mind to see how it responds."
            )

        if any(k in msg for k in ("how do you work", "how does your fusion", "how does this work", "explain", "architecture", "fusion")):
            return (
                "I blend three live cues together: eye-aligned facial expressions via YuNet and FERPlus ONNX, "
                "vocal pitch and energy via NumPy and SciPy, and the tone of your words. "
                "Everything runs smoothly on CPU and adapts to your natural resting expression."
            )

        # Natural greetings
        if any(k in msg for k in ("hello", "hi ", "hey", "good morning", "good evening", "good afternoon")) or msg in {"hi", "hey", "hello"}:
            if dominant == "happy":
                return "Hey! Good to see you smiling already. How's your day treating you so far?"
            if dominant in {"sad", "fearful"}:
                return "Hey there. You seem a little weighed down today—how are you holding up?"
            return "Hey there, good to talk with you. What's on your mind today?"

        if any(k in msg for k in ("thank", "thanks", "awesome", "cool", "nice", "good job")):
            return "Anytime at all. I'm right here whenever you want to talk things through or just check in."

        # Context-specific human responses
        if any(k in msg for k in ("exam", "college", "project", "viva", "presentation", "deadline", "assignment", "study")):
            if dominant in {"fearful", "sad", "angry"}:
                return (
                    "Deadlines and college projects can pile on a lot of quiet pressure. "
                    "Forget the whole mountain for a minute—what's the one small piece we can knock out first?"
                )
            return (
                "Nice, sounds like you're deep in project mode! "
                "How are you feeling about how it's coming together so far?"
            )

        if any(k in msg for k in ("tired", "sleepy", "exhausted", "bored", "long day", "burnt out", "drained")):
            return (
                "It really sounds like today took a lot out of you. "
                "Grab some water and give yourself a real pause—you don't have to push through everything tonight."
            )

        if any(k in msg for k in ("lonely", "alone", "miss", "nobody")):
            return (
                "Feeling alone like that can feel really heavy. I'm glad you said something—want to stay and chat for a bit about what's been going on?"
            )

        # Gentle observation when face vs voice/words diverge (humane empathy)
        contrast_note = ""
        if video_dom == "happy" and text_dom in {"sad", "fearful", "angry"}:
            contrast_note = "Even though you're putting on a brave smile, what you said sounds pretty heavy. "
        elif video_dom and audio_dom and video_dom != audio_dom and video_dom != "neutral" and audio_dom != "neutral":
            contrast_note = f"You seem to be holding two feelings at once right now—your expression looks {video_dom}, though your voice sounds a bit {audio_dom}. "

        shift_prefix = "You seemed to shift gears just now. " if mood_shift_note else ""

        pools = {
            "happy": [
                f"{shift_prefix}{contrast_note}You seem genuinely in good spirits right now. What's been the highlight of your day?",
                f"{shift_prefix}{contrast_note}It's nice hearing that warmth in how you're doing. Tell me more about what's going well.",
                f"{shift_prefix}{contrast_note}There's real lightness in your mood right now. What's got you feeling good?",
            ],
            "sad": [
                f"{shift_prefix}{contrast_note}That sounds really heavy to carry. Take your time—do you want to talk through what happened?",
                f"{shift_prefix}{contrast_note}I hear you, and it makes sense that you'd feel low right now. What's been weighing on you most?",
                f"{shift_prefix}{contrast_note}I'm sorry things feel tough at the moment. I'm right here listening whenever you want to share.",
            ],
            "angry": [
                f"{shift_prefix}{contrast_note}That sounds genuinely frustrating—anyone in your shoes would feel tense. What set it off?",
                f"{shift_prefix}{contrast_note}I can hear how irritating that is. Sometimes just getting it out helps—what happened?",
                f"{shift_prefix}{contrast_note}Sounds like things have been rubbing you the wrong way. Want to vent about it for a minute?",
            ],
            "fearful": [
                f"{shift_prefix}{contrast_note}It sounds like there's a lot of worry sitting on your shoulders right now. What's stressing you out most?",
                f"{shift_prefix}{contrast_note}When everything feels overwhelming at once, slowing down helps. Want to untangle it together one piece at a time?",
            ],
            "surprised": [
                f"{shift_prefix}{contrast_note}Whoa, that sounds like it came completely out of nowhere! What happened?",
                f"{shift_prefix}{contrast_note}That definitely sounds unexpected—tell me the whole story!",
            ],
            "disgusted": [
                f"{shift_prefix}{contrast_note}Oof, that really didn't sit right with you. What happened?",
            ],
            "neutral": [
                f"{shift_prefix}{contrast_note}You seem steady and grounded right now. How has your day been unfolding?",
                f"{shift_prefix}{contrast_note}I'm listening—feel free to share whatever's on your mind, whether it's big or just everyday stuff.",
                f"{shift_prefix}{contrast_note}Got it. Tell me a bit more about what's going through your head right now.",
            ],
        }

        candidates = pools.get(dominant, pools["neutral"])
        recent_replies = {
            t.get("text", "") for t in (history or [])[-6:] if t.get("role") == "assistant"
        }
        fresh = [c for c in candidates if c not in recent_replies]
        return random.choice(fresh or candidates)

    @staticmethod
    def _hindi_empathetic_reply(
        user_message: str,
        dominant: str,
        confidence: float,
        modalities: object,
        mood_shift_note: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        msg = user_message.lower().strip()
        pct = int(round(confidence * 100))
        emo_hi = _EMOTION_HI.get(dominant, dominant)

        src_names = []
        if isinstance(modalities, dict):
            if isinstance(modalities.get("video"), dict) and modalities["video"].get("active"):
                src_names.append("चेहरे")
            if isinstance(modalities.get("audio"), dict) and modalities["audio"].get("active"):
                src_names.append("आवाज़")
            if isinstance(modalities.get("text"), dict) and modalities["text"].get("active"):
                src_names.append("बातों")
        src = " और ".join(src_names) if src_names else "आवाज़ और बातों"

        if any(k in msg for k in ("कैसा लग", "कैसी लग", "मेरा मूड", "मेरी भावना", "how do i look", "my mood")):
            return (
                f"अभी आपके {src} से आप {emo_hi} लग रहे हैं ({pct}% विश्वास)। "
                "आप मुस्कुराकर या अलग टोन में बात करके लाइव बदलाव देख सकते हैं।"
            )

        if any(k in msg for k in ("कैसे काम", "कैसे समझ", "explain", "architecture", "fusion")):
            return (
                "मैं तीन चीज़ों को मिलाकर आपकी भावना समझता हूँ: "
                "कैमरे से चेहरे के भाव (YuNet और FERPlus ONNX), माइक से आवाज़ की पिच और एनर्जी, "
                "और आपकी कही हुई बातों का संदर्भ।"
            )

        if any(k in msg for k in ("नमस्ते", "नमस्कार", "हेलो", "हाय", "namaste", "hello", "hi", "hey")):
            if dominant == "happy":
                return "नमस्ते! आप अभी काफी खुश और सहज लग रहे हैं। आज क्या अच्छी बात हुई?"
            return "नमस्ते! बताइए, आज आपका दिन कैसा चल रहा है?"

        if any(k in msg for k in ("धन्यवाद", "शुक्रिया", "बहुत बढ़िया", "thanks", "thank")):
            return "आपका बहुत स्वागत है! मैं यहीं हूँ, जब भी बात करने का मन हो बताइए।"

        if any(k in msg for k in ("परीक्षा", "कॉलेज", "प्रोजेक्ट", "वाइवा", "टेंशन", "exam", "college", "project")):
            if dominant in {"fearful", "sad", "angry"}:
                return (
                    "कॉलेज और परीक्षा की टेंशन होना बिल्कुल स्वाभाविक है। "
                    "एक साथ सब कुछ सोचने के बजाय चलिए बस पहले छोटे काम से शुरुआत करते हैं—अभी सबसे ज़रूरी क्या है?"
                )
            return (
                "बहुत बढ़िया! प्रोजेक्ट पर मेहनत करते हुए आप काफी संतुलित लग रहे हैं। "
                "तैयारी कैसी चल रही है?"
            )

        shift_prefix = "अभी आपका मूड थोड़ा बदला हुआ लगा। " if mood_shift_note else ""
        pools = {
            "happy": [
                f"{shift_prefix}आपको खुश देखकर अच्छा लगा! आज किस बात ने आपका दिन बना दिया?",
                f"{shift_prefix}आपकी बातों और अंदाज़ में आज बहुत अच्छी ऊर्जा है। और बताइए, क्या चल रहा है?",
            ],
            "sad": [
                f"{shift_prefix}लगता है आज मन थोड़ा भारी है। आराम से बताइए, किस बात से उदासी हो रही है?",
                f"{shift_prefix}मैं आपकी बात ध्यान से सुन रहा हूँ—अगर दिल हल्का करना हो तो बेझिझक साझा कीजिए।",
            ],
            "angry": [
                f"{shift_prefix}लगता है कोई बात काफी खल रही है। एक गहरी सांस लीजिए—बताइए, क्या हुआ?",
                f"{shift_prefix}यह वाकई झुंझलाने वाली बात लग रही है। आप अपनी बात खुलकर कह सकते हैं।",
            ],
            "fearful": [
                f"{shift_prefix}थोड़ी चिंता या घबराहट महसूस हो रही है क्या? बताइए, किस बात की टेंशन सता रही है?",
                f"{shift_prefix}आप अकेले नहीं हैं—हम आराम से एक-एक करके हर बात सुलझा सकते हैं।",
            ],
            "surprised": [
                f"{shift_prefix}अरे वाह, यह तो काफी चौंकाने वाली बात लगी! पूरा किस्सा बताइए।",
            ],
            "disgusted": [
                f"{shift_prefix}लगता है कोई बात आपको बिल्कुल अच्छी नहीं लगी। क्या हुआ?",
            ],
            "neutral": [
                f"{shift_prefix}आप अभी बिल्कुल शांत और सहज लग रहे हैं। आज क्या चल रहा है, बताइए?",
                f"{shift_prefix}मैं ध्यान से सुन रहा हूँ—जो भी मन में हो, आराम से बात कर सकते हैं।",
            ],
        }
        candidates = pools.get(dominant, pools["neutral"])
        recent_replies = {
            t.get("text", "") for t in (history or [])[-6:] if t.get("role") == "assistant"
        }
        fresh = [c for c in candidates if c not in recent_replies]
        return random.choice(fresh or candidates)
