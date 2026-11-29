"""Fast conversational text emotion analyzer (<1 ms latency)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import EMOTIONS, uniform_distribution

# Weighted keyword lexicons across the 7 canonical emotions
_LEXICON: dict[str, dict[str, float]] = {
    "happy": {
        "happy": 1.4, "joy": 1.5, "excited": 1.5, "great": 1.1, "awesome": 1.4,
        "amazing": 1.4, "wonderful": 1.4, "love": 1.4, "loved": 1.3, "glad": 1.2,
        "good": 0.9, "fantastic": 1.5, "cheerful": 1.4, "delighted": 1.5,
        "grateful": 1.3, "thankful": 1.3, "proud": 1.3, "smile": 1.2, "laugh": 1.3,
        "yay": 1.4, "woohoo": 1.5, "haha": 1.2, "hehe": 1.1, "nice": 0.9,
        "brilliant": 1.3, "peaceful": 1.0, "relieved": 1.2, "thrilled": 1.5,
        "passed": 1.0, "celebrate": 1.3, "fun": 1.1, "enjoy": 1.2,
    },
    "sad": {
        "sad": 1.5, "unhappy": 1.4, "depressed": 1.6, "lonely": 1.5, "alone": 1.2,
        "cry": 1.4, "crying": 1.5, "tears": 1.4, "miss": 1.1, "missed": 1.1,
        "heartbroken": 1.6, "down": 0.9, "hopeless": 1.6, "tired": 0.9,
        "exhausted": 1.1, "disappointed": 1.4, "sorry": 0.8, "grief": 1.6,
        "hurt": 1.2, "failed": 1.3, "fail": 1.2, "miserable": 1.5, "gloomy": 1.4,
        "low": 0.8, "empty": 1.3, "lost": 1.0, "upset": 1.2, "regret": 1.3,
    },
    "angry": {
        "angry": 1.6, "mad": 1.4, "furious": 1.7, "annoyed": 1.3, "irritated": 1.3,
        "hate": 1.5, "frustrated": 1.4, "frustrating": 1.4, "rage": 1.6,
        "stupid": 1.2, "ridiculous": 1.2, "unfair": 1.3, "pissed": 1.6,
        "terrible": 1.1, "worst": 1.2, "shut": 0.9, "ugh": 1.2, "fed": 1.0,
        "outraged": 1.6, "hostile": 1.5, "resent": 1.4, "livid": 1.6,
    },
    "surprised": {
        "surprised": 1.5, "surprise": 1.4, "wow": 1.5, "whoa": 1.5, "omg": 1.5,
        "shocked": 1.5, "shocking": 1.5, "unbelievable": 1.4, "really": 0.7,
        "what": 0.5, "unexpected": 1.4, "astonished": 1.6, "amazed": 1.3,
        "no way": 1.4, "seriously": 0.8, "suddenly": 1.0, "incredible": 1.2,
    },
    "fearful": {
        "scared": 1.5, "afraid": 1.5, "fear": 1.5, "anxious": 1.5, "anxiety": 1.5,
        "nervous": 1.4, "worried": 1.4, "worry": 1.3, "terrified": 1.7,
        "panic": 1.6, "panicking": 1.6, "stressed": 1.3, "stress": 1.2,
        "scary": 1.4, "frightened": 1.5, "uneasy": 1.3, "dread": 1.5,
        "exam": 0.5, "interview": 0.5, "overwhelmed": 1.3, "phobia": 1.5,
    },
    "disgusted": {
        "disgusted": 1.6, "disgusting": 1.6, "gross": 1.5, "ew": 1.5, "eww": 1.6,
        "nasty": 1.4, "yuck": 1.6, "revolting": 1.6, "sickening": 1.5,
        "vile": 1.5, "repulsive": 1.6, "awful": 1.0, "horrible": 1.0, "cringe": 1.2,
    },
    "neutral": {
        "okay": 0.8, "ok": 0.8, "fine": 0.7, "normal": 1.0, "alright": 0.8,
        "hello": 0.9, "hi": 0.9, "hey": 0.8, "explain": 0.9, "tell": 0.7,
        "how": 0.6, "today": 0.6, "working": 0.7, "project": 0.7, "yes": 0.6,
    },
}

_NEGATIONS = {"not", "no", "never", "dont", "don't", "didnt", "didn't", "cant", "can't", "isnt", "isn't", "wasnt", "wasn't"}
_INTENSIFIERS = {"very": 1.35, "really": 1.3, "so": 1.25, "extremely": 1.5, "super": 1.35, "totally": 1.3, "too": 1.2}
_WORD_RE = re.compile(r"[a-zA-Z']+")


@dataclass
class TextEmotionResult:
    scores: dict[str, float]
    dominant: str
    confidence: float
    matched_cues: list[str]


class TextEmotionAnalyzer:
    """Rule-assisted lexical & structural sentiment/emotion scorer."""

    def analyze(self, text: str) -> TextEmotionResult:
        cleaned = (text or "").strip()
        if not cleaned:
            dist = uniform_distribution()
            return TextEmotionResult(scores=dist, dominant="neutral", confidence=0.0, matched_cues=[])

        tokens = _WORD_RE.findall(cleaned.lower())
        raw = {e: 0.0 for e in EMOTIONS}
        cues: list[str] = []

        for idx, token in enumerate(tokens):
            prev_word = tokens[idx - 1] if idx > 0 else ""
            prev2_word = tokens[idx - 2] if idx > 1 else ""
            negated = prev_word in _NEGATIONS or prev2_word in _NEGATIONS
            boost = _INTENSIFIERS.get(prev_word, 1.0)

            for emotion, table in _LEXICON.items():
                if token in table:
                    weight = table[token] * boost
                    if negated:
                        if emotion == "happy":
                            raw["sad"] += weight * 0.8
                            cues.append(f"not {token}->sad")
                        elif emotion in {"sad", "angry", "fearful"}:
                            raw["neutral"] += weight * 0.5
                            cues.append(f"not {token}->neutral")
                        else:
                            raw[emotion] += weight * 0.2
                    else:
                        raw[emotion] += weight
                        if emotion != "neutral":
                            cues.append(token)

        # Punctuation & casing cues
        exclamations = cleaned.count("!")
        questions = cleaned.count("?")
        if exclamations >= 1:
            raw["surprised"] += min(0.6, 0.25 * exclamations)
            if raw["happy"] > 0:
                raw["happy"] += 0.25 * min(exclamations, 2)
            if raw["angry"] > 0:
                raw["angry"] += 0.3 * min(exclamations, 2)
        if questions >= 1 and sum(raw[e] for e in EMOTIONS if e != "neutral") < 0.8:
            raw["surprised"] += 0.25

        # Uppercase shouting boost
        alpha_chars = [c for c in cleaned if c.isalpha()]
        if len(alpha_chars) >= 6:
            upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
            if upper_ratio > 0.6:
                if raw["angry"] >= raw["happy"]:
                    raw["angry"] += 0.55
                else:
                    raw["happy"] += 0.45

        total_signal = sum(v for k, v in raw.items() if k != "neutral")
        if total_signal < 0.15:
            raw["neutral"] += 1.4
            confidence = 0.28 if len(tokens) >= 2 else 0.15
        else:
            raw["neutral"] += 0.25
            confidence = min(0.95, 0.35 + 0.22 * total_signal)

        denom = sum(raw.values()) or 1.0
        scores = {e: round(raw[e] / denom, 4) for e in EMOTIONS}
        dominant = max(scores, key=lambda k: scores[k])
        return TextEmotionResult(
            scores=scores,
            dominant=dominant,
            confidence=round(confidence, 4),
            matched_cues=cues[:6],
        )
