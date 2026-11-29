"""Confidence-weighted multimodal fusion + adaptive EMA + real-time mood-shift detector."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import EMOTIONS, uniform_distribution


@dataclass
class ModalitySnapshot:
    scores: dict[str, float]
    confidence: float
    active: bool
    cues: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


class MultimodalFusionEngine:
    """Fuses Video, Audio, and Text signals with adaptive EMA and mood-shift event tracking."""

    def __init__(
        self,
        base_weights: dict[str, float] | None = None,
        ema_alpha: float = 0.42,
        modality_ttl_sec: float = 10.0,
    ) -> None:
        self.base_weights = base_weights or {
            "video": 0.42,
            "audio": 0.30,
            "text": 0.28,
        }
        self.ema_alpha = ema_alpha
        self.modality_ttl_sec = modality_ttl_sec
        self._ema_scores: dict[str, float] = uniform_distribution()
        self._prev_dominant: str = "neutral"
        self._last_shift_time: float = 0.0
        self._snapshots: dict[str, ModalitySnapshot] = {
            "video": ModalitySnapshot(scores=uniform_distribution(), confidence=0.0, active=False, timestamp=0.0),
            "audio": ModalitySnapshot(scores=uniform_distribution(), confidence=0.0, active=False, timestamp=0.0),
            "text": ModalitySnapshot(scores=uniform_distribution(), confidence=0.0, active=False, timestamp=0.0),
        }

    def update_modality(
        self,
        modality: str,
        scores: dict[str, float],
        confidence: float,
        active: bool = True,
        cues: list[str] | None = None,
        cue: str = "",
    ) -> None:
        if modality not in self._snapshots:
            raise ValueError(f"Unknown modality: {modality}")
        normalized = self._normalize(scores)
        merged_cues = list(cues or [])
        if cue and cue not in merged_cues:
            merged_cues.insert(0, cue)
        self._snapshots[modality] = ModalitySnapshot(
            scores=normalized,
            confidence=max(0.0, min(1.0, float(confidence))),
            active=active,
            cues=merged_cues,
            timestamp=time.time(),
        )

    def fuse(self, trigger_source: str = "fusion") -> dict[str, object]:
        now = time.time()
        effective_weights: dict[str, float] = {}

        for modality, snap in self._snapshots.items():
            ttl = 25.0 if modality == "text" else self.modality_ttl_sec
            is_fresh = snap.active and (now - snap.timestamp) <= ttl and snap.confidence > 0.05
            if is_fresh:
                dom = max(snap.scores, key=lambda k: snap.scores[k])
                expressive_boost = 1.25 if dom != "neutral" else 0.90
                effective_weights[modality] = self.base_weights[modality] * snap.confidence * expressive_boost
            else:
                effective_weights[modality] = 0.0

        total_w = sum(effective_weights.values())
        if total_w <= 1e-6:
            raw_fused = uniform_distribution()
            fused_confidence = 0.15
            norm_weights = {m: 0.0 for m in self._snapshots}
        else:
            raw_fused = {e: 0.0 for e in EMOTIONS}
            norm_weights = {m: round(w / total_w, 4) for m, w in effective_weights.items()}
            for modality, w_norm in norm_weights.items():
                if w_norm > 0:
                    snap_scores = self._snapshots[modality].scores
                    for e in EMOTIONS:
                        raw_fused[e] += w_norm * snap_scores.get(e, 0.0)
            raw_fused = self._normalize(raw_fused)
            active_confs = [
                self._snapshots[m].confidence
                for m, w in effective_weights.items()
                if w > 0
            ]
            fused_confidence = min(0.98, sum(active_confs) / len(active_confs))

        raw_dom = max(raw_fused, key=lambda k: raw_fused[k])
        alpha = (
            min(0.95, self.ema_alpha + 0.18)
            if (raw_dom != self._prev_dominant and raw_fused[raw_dom] > 0.36)
            else self.ema_alpha
        )

        smoothed = {
            e: alpha * raw_fused[e] + (1.0 - alpha) * self._ema_scores[e]
            for e in EMOTIONS
        }
        self._ema_scores = self._normalize(smoothed)

        dominant = max(self._ema_scores, key=lambda k: self._ema_scores[k])
        mood_shift = None
        if dominant != self._prev_dominant and (now - self._last_shift_time) > 1.8:
            mood_shift = {
                "from": self._prev_dominant,
                "to": dominant,
                "from_emotion": self._prev_dominant,
                "to_emotion": dominant,
                "source": trigger_source,
                "confidence": round(fused_confidence, 4),
                "timestamp": now,
                "cues": self._collect_active_cues(now),
            }
            self._prev_dominant = dominant
            self._last_shift_time = now
        elif dominant != self._prev_dominant and self.ema_alpha >= 0.99:
            mood_shift = {
                "from": self._prev_dominant,
                "to": dominant,
                "from_emotion": self._prev_dominant,
                "to_emotion": dominant,
                "source": trigger_source,
                "confidence": round(fused_confidence, 4),
                "timestamp": now,
                "cues": self._collect_active_cues(now),
            }
            self._prev_dominant = dominant

        return {
            "dominant_emotion": dominant,
            "confidence": round(fused_confidence, 4),
            "scores": {e: round(self._ema_scores[e], 4) for e in EMOTIONS},
            "modality_weights": norm_weights,
            "mood_shift": mood_shift,
            "active_cues": self._collect_active_cues(now),
            "modalities": {
                m: {
                    "active": (now - s.timestamp) <= (25.0 if m == "text" else self.modality_ttl_sec) and s.active,
                    "confidence": round(s.confidence, 4),
                    "dominant": max(s.scores, key=lambda k: s.scores[k]),
                    "cue": s.cues[0] if s.cues else "",
                    "cues": s.cues,
                    "scores": {e: round(s.scores.get(e, 0.0), 4) for e in EMOTIONS},
                }
                for m, s in self._snapshots.items()
            },
        }

    def _collect_active_cues(self, now: float) -> list[str]:
        cues: list[str] = []
        for m, snap in self._snapshots.items():
            ttl = 25.0 if m == "text" else self.modality_ttl_sec
            if snap.active and (now - snap.timestamp) <= ttl and snap.cues:
                cues.extend(snap.cues[:2])
        return cues[:5]

    def reset(self) -> None:
        self._ema_scores = uniform_distribution()
        self._prev_dominant = "neutral"
        self._last_shift_time = 0.0
        for m in self._snapshots:
            self._snapshots[m] = ModalitySnapshot(
                scores=uniform_distribution(), confidence=0.0, active=False, timestamp=0.0
            )

    @staticmethod
    def _normalize(scores: dict[str, float]) -> dict[str, float]:
        clipped = {e: max(0.0, float(scores.get(e, 0.0))) for e in EMOTIONS}
        total = sum(clipped.values())
        if total <= 1e-9:
            return uniform_distribution()
        return {e: clipped[e] / total for e in EMOTIONS}
