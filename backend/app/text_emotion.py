"""Fast conversational text emotion analyzer (<1 ms latency, English + Hindi/Hinglish)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import EMOTIONS, uniform_distribution

# Weighted keyword lexicons across the 7 canonical emotions
_LEXICON: dict[str, dict[str, float]] = {
    "happy": {
        "happy": 1.4, "joy": 1.5, "joyful": 1.5, "excited": 1.5, "great": 1.1, "awesome": 1.4,
        "amazing": 1.4, "wonderful": 1.4, "love": 1.4, "loved": 1.3, "glad": 1.2,
        "good": 0.9, "fantastic": 1.5, "cheerful": 1.4, "delighted": 1.5,
        "grateful": 1.3, "thankful": 1.3, "proud": 1.3, "smile": 1.2, "smiling": 1.3,
        "laugh": 1.3, "laughing": 1.3, "yay": 1.4, "woohoo": 1.5, "haha": 1.2, "hehe": 1.1,
        "nice": 0.9, "brilliant": 1.3, "peaceful": 1.0, "relieved": 1.2, "thrilled": 1.5,
        "passed": 1.0, "celebrate": 1.3, "fun": 1.1, "enjoy": 1.2, "calm": 0.9, "relaxed": 1.0,
        "blessed": 1.3, "hopeful": 1.2,
        "खुश": 1.5, "खुशी": 1.5, "प्रसन्न": 1.5, "मज़ा": 1.3, "मजा": 1.3,
        "बढ़िया": 1.3, "अच्छा": 1.0, "अच्छी": 1.0, "शानदार": 1.4, "जबरदस्त": 1.4,
        "प्यार": 1.4, "हँसी": 1.3, "हंसी": 1.3, "मुस्कान": 1.3, "उत्साहित": 1.5,
        "धन्यवाद": 1.2, "शुक्रिया": 1.2, "मस्त": 1.3, "बेहतरीन": 1.4, "सफल": 1.2,
        "khush": 1.5, "khushi": 1.5, "badhiya": 1.3, "badiya": 1.3, "mast": 1.3,
        "shandar": 1.4, "mazaa": 1.3, "maza": 1.3, "achha": 1.0, "accha": 1.0,
        "pyaar": 1.3, "sukoon": 1.2, "zabardast": 1.4,
    },
    "sad": {
        "sad": 1.5, "unhappy": 1.4, "depressed": 1.6, "lonely": 1.5, "alone": 1.2,
        "cry": 1.4, "crying": 1.5, "tears": 1.4, "miss": 1.1, "missed": 1.1,
        "heartbroken": 1.6, "down": 0.9, "hopeless": 1.6, "tired": 0.9,
        "exhausted": 1.1, "disappointed": 1.4, "sorry": 0.8, "grief": 1.6,
        "hurt": 1.2, "failed": 1.3, "fail": 1.2, "miserable": 1.5, "gloomy": 1.4,
        "low": 0.8, "empty": 1.3, "lost": 1.0, "upset": 1.2, "regret": 1.3,
        "drained": 1.2, "numb": 1.3, "broken": 1.3,
        "उदास": 1.5, "दुखी": 1.5, "दुःखी": 1.5, "दुख": 1.4, "दुःख": 1.4,
        "अकेला": 1.4, "अकेली": 1.4, "रोना": 1.5, "रो": 1.2, "आंसू": 1.5, "आँसू": 1.5,
        "निराश": 1.4, "परेशान": 1.1, "थका": 1.0, "थकान": 1.0, "टूटा": 1.3,
        "बुरा": 1.1, "मायूस": 1.5, "अफसोस": 1.3, "गम": 1.5, "दर्द": 1.3,
        "udaas": 1.5, "udas": 1.5, "dukhi": 1.5, "dukh": 1.4, "akela": 1.4,
        "rona": 1.4, "aansu": 1.4, "niraash": 1.4, "mayoos": 1.5, "dard": 1.2,
        "thak": 1.0, "bura": 1.1,
    },
    "angry": {
        "angry": 1.6, "mad": 1.4, "furious": 1.7, "annoyed": 1.3, "irritated": 1.3,
        "hate": 1.5, "frustrated": 1.4, "frustrating": 1.4, "rage": 1.6,
        "stupid": 1.2, "ridiculous": 1.2, "unfair": 1.3, "pissed": 1.6,
        "terrible": 1.1, "worst": 1.2, "shut": 0.9, "ugh": 1.2, "fed": 1.0,
        "outraged": 1.6, "hostile": 1.5, "resent": 1.4, "livid": 1.6, "annoying": 1.3,
        "गुस्सा": 1.6, "क्रोध": 1.6, "चिढ़": 1.4, "नफ़रत": 1.5, "नफरत": 1.5,
        "बकवास": 1.3, "बेकार": 1.2, "झल्लाहट": 1.4, "भड़का": 1.5, "नाराज़": 1.3, "नाराज": 1.3,
        "गलत": 0.9, "खराब": 1.1, "तंग": 1.3,
        "gussa": 1.6, "naraz": 1.3, "nafrat": 1.5, "bakwas": 1.3, "bekar": 1.2,
        "chidh": 1.4, "tang": 1.2, "krodh": 1.6,
    },
    "surprised": {
        "surprised": 1.5, "surprise": 1.4, "wow": 1.5, "whoa": 1.5, "omg": 1.5,
        "shocked": 1.5, "shocking": 1.5, "unbelievable": 1.4, "really": 0.7,
        "what": 0.5, "unexpected": 1.4, "astonished": 1.6, "amazed": 1.3,
        "seriously": 0.8, "suddenly": 1.0, "incredible": 1.2, "wait": 0.5,
        "हैरान": 1.5, "आश्चर्य": 1.5, "चौंक": 1.5, "अरे": 1.0, "वाह": 1.2,
        "सच": 0.7, "अचानक": 1.1, "कमाल": 1.1, "अविश्वसनीय": 1.4, "क्या": 0.5,
        "hairan": 1.5, "achanak": 1.1, "kamaal": 1.1, "sach": 0.7, "arey": 1.0,
    },
    "fearful": {
        "scared": 1.5, "afraid": 1.5, "fear": 1.5, "anxious": 1.5, "anxiety": 1.5,
        "nervous": 1.4, "worried": 1.4, "worry": 1.3, "terrified": 1.7,
        "panic": 1.6, "panicking": 1.6, "stressed": 1.4, "stress": 1.3,
        "scary": 1.4, "frightened": 1.5, "uneasy": 1.3, "dread": 1.5,
        "exam": 0.5, "interview": 0.5, "overwhelmed": 1.4, "phobia": 1.5, "deadline": 0.8,
        "डर": 1.6, "डरा": 1.5, "डरी": 1.5, "भय": 1.6, "चिंता": 1.4, "चिंतित": 1.5,
        "घबराहट": 1.6, "घबरा": 1.5, "टेंशन": 1.4, "तनाव": 1.4, "परीक्षा": 0.6,
        "इंटरव्यू": 0.5, "खौफ": 1.6, "दबाव": 1.2,
        "dar": 1.5, "darr": 1.6, "ghabrahat": 1.6, "ghabra": 1.5, "chinta": 1.4,
        "tension": 1.4, "tanaav": 1.4, "pariksha": 0.6,
    },
    "disgusted": {
        "disgusted": 1.6, "disgusting": 1.6, "gross": 1.5, "ew": 1.5, "eww": 1.6,
        "nasty": 1.4, "yuck": 1.6, "revolting": 1.6, "sickening": 1.5,
        "vile": 1.5, "repulsive": 1.6, "awful": 1.0, "horrible": 1.0, "cringe": 1.2,
        "घिन": 1.6, "घिनौना": 1.6, "गंदा": 1.4, "गंदी": 1.4, "बदबू": 1.5,
        "घृणा": 1.6, "छी": 1.6, "अजीब": 0.9, "घटिया": 1.4,
        "ghin": 1.6, "ghinauna": 1.6, "ganda": 1.4, "chhi": 1.6, "ghatiya": 1.4,
    },
    "neutral": {
        "okay": 0.8, "ok": 0.8, "fine": 0.7, "normal": 1.0, "alright": 0.8,
        "hello": 0.9, "hi": 0.9, "hey": 0.8, "explain": 0.9, "tell": 0.7,
        "how": 0.6, "today": 0.6, "working": 0.7, "project": 0.7, "yes": 0.6,
        "नमस्ते": 0.9, "नमस्कार": 0.9, "ठीक": 0.8, "सामान्य": 1.0, "हां": 0.6,
        "हाँ": 0.6, "बताओ": 0.7, "कैसे": 0.6, "आज": 0.6, "प्रोजेक्ट": 0.7,
        "namaste": 0.9, "theek": 0.8, "thik": 0.8, "haan": 0.6, "kaise": 0.6,
    },
}

_PHRASE_LEXICON: list[tuple[str, str, float]] = [
    ("no way", "surprised", 1.5),
    ("what the heck", "surprised", 1.3),
    ("stressed out", "fearful", 1.6),
    ("freaking out", "fearful", 1.6),
    ("burnt out", "sad", 1.5),
    ("burned out", "sad", 1.5),
    ("let down", "sad", 1.4),
    ("feel bad", "sad", 1.4),
    ("not okay", "sad", 1.4),
    ("not ok", "sad", 1.3),
    ("fed up", "angry", 1.6),
    ("pissed off", "angry", 1.7),
    ("makes me mad", "angry", 1.5),
    ("feels great", "happy", 1.5),
    ("feel good", "happy", 1.4),
    ("so good", "happy", 1.3),
    ("maza aa gaya", "happy", 1.6),
    ("dil khush", "happy", 1.6),
    ("mann udaas", "sad", 1.6),
    ("bura lag", "sad", 1.4),
    ("dimag kharab", "angry", 1.6),
]

_EMOJI_MAP: dict[str, tuple[str, float]] = {
    "😊": ("happy", 1.2), "😄": ("happy", 1.3), "😁": ("happy", 1.3), "🙂": ("happy", 0.9),
    "❤️": ("happy", 1.2), "🎉": ("happy", 1.2), ":)": ("happy", 1.0), ":-)": ("happy", 1.0),
    "😢": ("sad", 1.3), "😭": ("sad", 1.5), "😔": ("sad", 1.3), "💔": ("sad", 1.4),
    ":(": ("sad", 1.1), ":-(": ("sad", 1.1),
    "😠": ("angry", 1.4), "😡": ("angry", 1.5), "🤬": ("angry", 1.6),
    "😲": ("surprised", 1.3), "😮": ("surprised", 1.2), "🤯": ("surprised", 1.4),
    "😨": ("fearful", 1.3), "😰": ("fearful", 1.4), "😱": ("fearful", 1.5),
    "🤢": ("disgusted", 1.4), "🤮": ("disgusted", 1.5),
}

_NEGATIONS = {
    "not", "no", "never", "dont", "don't", "didnt", "didn't", "cant", "can't", "isnt", "isn't", "wasnt", "wasn't",
    "नहीं", "नही", "ना", "मत", "बिलकुल",
    "nahi", "nahin", "na", "mat",
}
_INTENSIFIERS = {
    "very": 1.35, "really": 1.3, "so": 1.25, "extremely": 1.5, "super": 1.35, "totally": 1.3, "too": 1.2,
    "बहुत": 1.4, "काफी": 1.3, "ज़्यादा": 1.35, "ज्यादा": 1.35, "एकदम": 1.4, "अत्यधिक": 1.5,
    "bahut": 1.4, "bohot": 1.4, "kaafi": 1.3, "zyada": 1.35, "ekdum": 1.4,
}
_DIMINISHERS = {"slightly", "little", "bit", "somewhat", "kinda", "thoda", "thodi", "कम"}
_CONTRASTIVE = {"but", "however", "yet", "though", "although", "पर", "लेकिन", "मगर", "lekin", "par", "magar"}
_WORD_RE = re.compile(r"[a-zA-Z'\u0900-\u097F]+")


@dataclass
class TextEmotionResult:
    scores: dict[str, float]
    dominant: str
    confidence: float
    matched_cues: list[str]
    detected_script: str = "en"


class TextEmotionAnalyzer:
    """Negation-, phrase-, contrast-, and emoji-aware affective text analyzer (EN + HI)."""

    def analyze(self, text: str) -> TextEmotionResult:
        cleaned = (text or "").strip()
        if not cleaned:
            dist = uniform_distribution()
            return TextEmotionResult(scores=dist, dominant="neutral", confidence=0.0, matched_cues=[])

        has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in cleaned)
        lowered = cleaned.lower()
        tokens = _WORD_RE.findall(lowered)
        raw = {e: 0.0 for e in EMOTIONS}
        cues: list[str] = []

        # Contrastive conjunction split: words after the last "but/lekin/however" carry higher weight
        last_contrast_idx = -1
        for i, tok in enumerate(tokens):
            if tok in _CONTRASTIVE:
                last_contrast_idx = i

        # 1. Multi-word idioms/phrases
        for phrase, emo, p_weight in _PHRASE_LEXICON:
            if phrase in lowered:
                raw[emo] += p_weight
                cues.append(phrase)

        # 2. Emoji & emoticon cues
        for symbol, (emo, e_weight) in _EMOJI_MAP.items():
            if symbol in cleaned:
                raw[emo] += e_weight
                cues.append(symbol)

        # 3. Token-level scoring with negation window, intensifiers, diminishers, and contrast focus
        for idx, token in enumerate(tokens):
            prev_word = tokens[idx - 1] if idx > 0 else ""
            prev2_word = tokens[idx - 2] if idx > 1 else ""
            next_word = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            next2_word = tokens[idx + 2] if idx + 2 < len(tokens) else ""
            negated = (
                prev_word in _NEGATIONS
                or prev2_word in _NEGATIONS
                or next_word in _NEGATIONS
                or next2_word in _NEGATIONS
            )
            boost = _INTENSIFIERS.get(prev_word, 1.0)
            if prev_word in _DIMINISHERS or prev2_word in _DIMINISHERS:
                boost *= 0.72

            clause_mult = 1.0
            if last_contrast_idx != -1:
                clause_mult = 1.45 if idx > last_contrast_idx else 0.60

            for emotion, table in _LEXICON.items():
                if token in table:
                    weight = table[token] * boost * clause_mult
                    if negated:
                        if emotion == "happy":
                            raw["sad"] += weight * 0.85
                            cues.append(f"not {token}->sad")
                        elif emotion in {"sad", "angry", "fearful"}:
                            raw["neutral"] += weight * 0.55
                            cues.append(f"not {token}->neutral")
                        else:
                            raw[emotion] += weight * 0.2
                    else:
                        raw[emotion] += weight
                        if emotion != "neutral":
                            cues.append(token)

        # 4. Punctuation & casing cues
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

        alpha_chars = [c for c in cleaned if c.isascii() and c.isalpha()]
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
            matched_cues=list(dict.fromkeys(cues))[:6],
            detected_script="hi" if has_devanagari else "en",
        )
