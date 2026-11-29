"""Real-time vocal acoustic prosody & speaker-adaptive emotion detector."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct, rfft, rfftfreq

from .config import EMOTIONS, uniform_distribution


@dataclass
class AudioEmotionResult:
    speech_detected: bool
    scores: dict[str, float]
    dominant: str
    confidence: float
    rms_energy: float
    pitch_hz: float
    spectral_centroid_hz: float
    zero_crossing_rate: float
    pitch_delta_hz: float
    energy_delta_pct: float
    cue: str
    inference_ms: float


class AudioEmotionAnalyzer:
    """Adaptive acoustic prosody analyzer tracking pitch, jitter, energy, timbre, and mood shifts."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._prev_spectrum: np.ndarray | None = None
        self._noise_floor: float = 0.0055
        self._baseline_rms: float | None = None
        self._baseline_pitch: float | None = None
        self._baseline_centroid: float | None = None

    def reset_baseline(self) -> None:
        self._baseline_rms = None
        self._baseline_pitch = None
        self._baseline_centroid = None
        self._prev_spectrum = None

    def analyze_base64_pcm16(
        self, b64_pcm: str, sample_rate: int | None = None
    ) -> AudioEmotionResult:
        t0 = time.perf_counter()
        sr = sample_rate or self.sample_rate
        try:
            raw_bytes = base64.b64decode(b64_pcm)
            pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            pcm = np.zeros(0, dtype=np.float32)

        return self.analyze_samples(pcm, sample_rate=sr, start_time=t0)

    def analyze_samples(
        self,
        samples: np.ndarray,
        sample_rate: int | None = None,
        start_time: float | None = None,
    ) -> AudioEmotionResult:
        t0 = start_time or time.perf_counter()
        sr = sample_rate or self.sample_rate

        if samples.size < int(sr * 0.12):
            return self._silent_result(0.0, t0)

        sig = samples - np.mean(samples)
        rms = float(np.sqrt(np.mean(sig ** 2)))

        vad_threshold = max(0.0055, min(0.025, self._noise_floor * 1.85))
        if rms < vad_threshold:
            if rms > 0.0005:
                self._noise_floor = 0.92 * self._noise_floor + 0.08 * rms
            return self._silent_result(rms, t0)

        zcr = float(np.mean(np.abs(np.diff(np.signbit(sig)))))

        window = np.hanning(sig.size)
        mag = np.abs(rfft(sig * window)) + 1e-9
        freqs = rfftfreq(sig.size, d=1.0 / sr)
        centroid = float(np.sum(freqs * mag) / np.sum(mag))

        # High-to-low spectral energy balance (tense/strained vs warm/soft)
        power = mag ** 2
        low_band = float(np.sum(power[freqs < 650.0])) + 1e-9
        high_band = float(np.sum(power[freqs >= 2000.0]))
        hf_ratio = high_band / low_band

        norm_mag = mag / (np.linalg.norm(mag) + 1e-9)
        flux = 0.0
        if self._prev_spectrum is not None and self._prev_spectrum.size == norm_mag.size:
            flux = float(np.sqrt(np.sum((norm_mag - self._prev_spectrum) ** 2)))
        self._prev_spectrum = norm_mag

        pitch_hz = self._estimate_pitch(sig, sr)
        pitch_jitter = self._estimate_pitch_jitter(sig, sr)

        frame_len = max(1, sig.size // 8)
        sub_energies = np.array(
            [
                float(np.sqrt(np.mean(sig[i * frame_len : (i + 1) * frame_len] ** 2)))
                for i in range(8)
            ],
            dtype=np.float32,
        )
        energy_std = float(np.std(sub_energies))
        energy_cv = energy_std / max(float(np.mean(sub_energies)), 1e-4)

        mfcc = self._compute_mfcc(mag, freqs, n_mfcc=13)
        mfcc1 = float(mfcc[1]) if mfcc.size > 1 else 0.0

        if self._baseline_rms is None:
            self._baseline_rms = rms
        if self._baseline_centroid is None:
            self._baseline_centroid = centroid
        if pitch_hz > 0 and self._baseline_pitch is None:
            self._baseline_pitch = pitch_hz

        pitch_delta = (pitch_hz - self._baseline_pitch) if (pitch_hz > 0 and self._baseline_pitch) else 0.0
        energy_ratio = rms / max(self._baseline_rms, 0.008)
        energy_delta_pct = (energy_ratio - 1.0) * 100.0
        centroid_delta = centroid - self._baseline_centroid

        self._baseline_rms = 0.94 * self._baseline_rms + 0.06 * rms
        self._baseline_centroid = 0.94 * self._baseline_centroid + 0.06 * centroid
        if pitch_hz > 0 and self._baseline_pitch is not None:
            self._baseline_pitch = 0.92 * self._baseline_pitch + 0.08 * pitch_hz

        abs_arousal = (
            0.38 * min(1.0, rms / 0.11)
            + 0.28 * min(1.0, max(0.0, (pitch_hz - 105.0) / 160.0))
            + 0.18 * min(1.0, max(0.0, (centroid - 650.0) / 2100.0))
            + 0.16 * min(1.0, energy_std / 0.045)
        )
        shift_boost = (
            0.35 * np.tanh(energy_delta_pct / 45.0)
            + 0.35 * np.tanh(pitch_delta / 45.0)
            + 0.20 * np.tanh(centroid_delta / 500.0)
        )
        arousal = float(np.clip(abs_arousal + 0.22 * shift_boost, 0.0, 1.0))
        sharpness = min(1.0, zcr / 0.16) + min(1.0, flux * 1.5) + min(0.6, hf_ratio * 0.45)

        raw = {e: 0.03 for e in EMOTIONS}
        cue = ""

        if arousal >= 0.58 or energy_delta_pct > 40.0 or pitch_delta > 38.0:
            if pitch_jitter > 24.0 and energy_cv > 0.35 and rms < 0.09:
                raw["fearful"] += 0.46 + 0.18 * arousal
                raw["surprised"] += 0.22
                raw["sad"] += 0.12
                cue = "Trembling or anxious vocal cadence"
            elif sharpness > 1.18 and (rms > 0.065 or energy_delta_pct > 45.0):
                raw["angry"] += 0.50 + 0.22 * arousal
                raw["surprised"] += 0.18
                raw["fearful"] += 0.12
                cue = "Vocal tension & high energy"
            elif pitch_delta > 32.0 and energy_std > 0.018:
                raw["surprised"] += 0.44
                raw["happy"] += 0.34
                cue = f"Pitch rose +{pitch_delta:.0f} Hz"
            elif pitch_hz > 170 or mfcc1 < 0 or energy_std > 0.015:
                raw["happy"] += 0.48 + 0.18 * arousal
                raw["surprised"] += 0.22
                cue = "Upbeat & expressive voice"
            else:
                raw["happy"] += 0.38
                raw["surprised"] += 0.28
                raw["angry"] += 0.18
                cue = "Elevated vocal energy"
        elif arousal >= 0.30:
            if energy_delta_pct < -28.0 or pitch_delta < -25.0:
                raw["sad"] += 0.48
                raw["neutral"] += 0.30
                cue = "Voice softened & pitch dipped"
            elif pitch_jitter > 28.0 and centroid > 1250:
                raw["fearful"] += 0.40
                raw["neutral"] += 0.30
                cue = "Unsteady vocal tone"
            elif pitch_hz >= 160 and energy_std > 0.014:
                raw["happy"] += 0.42
                raw["neutral"] += 0.30
                cue = "Warm conversational tone"
            elif centroid < 1000 and energy_std < 0.013:
                raw["sad"] += 0.38
                raw["neutral"] += 0.36
                cue = "Quiet, subdued tone"
            else:
                raw["neutral"] += 0.50
                raw["happy"] += 0.18
                cue = "Steady conversational tone"
        else:
            if rms < 0.030 and (pitch_hz == 0.0 or pitch_hz < 150):
                raw["sad"] += 0.50
                raw["neutral"] += 0.30
                raw["fearful"] += 0.10
                cue = "Soft, low-energy speech"
            else:
                raw["neutral"] += 0.55
                raw["sad"] += 0.20
                cue = "Calm speech"

        total = sum(raw.values()) or 1.0
        scores = {e: round(raw[e] / total, 4) for e in EMOTIONS}
        dominant = max(scores, key=lambda k: scores[k])

        sorted_probs = sorted(scores.values(), reverse=True)
        margin = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
        confidence = min(0.93, max(0.38, 0.42 + 0.36 * min(1.0, rms / 0.09) + 0.25 * margin))

        return AudioEmotionResult(
            speech_detected=True,
            scores=scores,
            dominant=dominant,
            confidence=round(confidence, 4),
            rms_energy=round(rms, 5),
            pitch_hz=round(pitch_hz, 1),
            spectral_centroid_hz=round(centroid, 1),
            zero_crossing_rate=round(zcr, 4),
            pitch_delta_hz=round(pitch_delta, 1),
            energy_delta_pct=round(energy_delta_pct, 1),
            cue=cue,
            inference_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def _silent_result(self, rms: float, t0: float) -> AudioEmotionResult:
        return AudioEmotionResult(
            speech_detected=False,
            scores=uniform_distribution(),
            dominant="neutral",
            confidence=0.0,
            rms_energy=round(rms, 5),
            pitch_hz=0.0,
            spectral_centroid_hz=0.0,
            zero_crossing_rate=0.0,
            pitch_delta_hz=0.0,
            energy_delta_pct=0.0,
            cue="",
            inference_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @staticmethod
    def _estimate_pitch(sig: np.ndarray, sr: int) -> float:
        """Normalized autocorrelation F0 estimator with parabolic peak interpolation."""
        chunk = sig[: min(sig.size, 4096)]
        if chunk.size < 512:
            return 0.0
        min_lag = max(1, int(sr / 420.0))
        max_lag = min(chunk.size // 2, int(sr / 75.0))
        if max_lag <= min_lag:
            return 0.0

        corr = np.correlate(chunk, chunk, mode="full")[chunk.size - 1 :]
        if corr[0] <= 1e-8:
            return 0.0

        # Normalize by overlapping window energy to avoid low-lag bias
        sq = chunk ** 2
        cum = np.concatenate(([0.0], np.cumsum(sq)))
        lags = np.arange(min_lag, max_lag)
        e1 = cum[chunk.size - lags]
        e2 = cum[chunk.size] - cum[lags]
        denom = np.sqrt(np.maximum(e1 * e2, 1e-12))
        norm_corr = corr[min_lag:max_lag] / denom

        rel_idx = int(np.argmax(norm_corr))
        if norm_corr[rel_idx] < 0.35:
            return 0.0

        # Parabolic interpolation around peak
        refined_lag = float(rel_idx + min_lag)
        if 0 < rel_idx < norm_corr.size - 1:
            y0, y1, y2 = norm_corr[rel_idx - 1], norm_corr[rel_idx], norm_corr[rel_idx + 1]
            denom_p = 2.0 * (2.0 * y1 - y0 - y2)
            if abs(denom_p) > 1e-9:
                refined_lag += float(np.clip((y0 - y2) / denom_p, -0.5, 0.5))

        return float(sr / max(refined_lag, 1.0))

    @classmethod
    def _estimate_pitch_jitter(cls, sig: np.ndarray, sr: int) -> float:
        if sig.size < 1800:
            return 0.0
        third = sig.size // 3
        pitches = [
            cls._estimate_pitch(sig[i * third : (i + 1) * third], sr) for i in range(3)
        ]
        voiced = [p for p in pitches if p > 0]
        if len(voiced) < 2:
            return 0.0
        return float(np.std(voiced))

    @staticmethod
    def _compute_mfcc(mag: np.ndarray, freqs: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        n_mels = 20
        low_mel = 0.0
        high_mel = 2595.0 * np.log10(1.0 + (freqs[-1] if freqs.size else 8000.0) / 700.0)
        mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
        hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
        energies = np.zeros(n_mels, dtype=np.float32)
        power = mag ** 2
        for m in range(1, n_mels + 1):
            f_left, f_center, f_right = hz_points[m - 1], hz_points[m], hz_points[m + 1]
            left_slope = np.clip((freqs - f_left) / max(f_center - f_left, 1e-6), 0.0, 1.0)
            right_slope = np.clip((f_right - freqs) / max(f_right - f_center, 1e-6), 0.0, 1.0)
            tri = np.minimum(left_slope, right_slope)
            energies[m - 1] = float(np.sum(power * tri))
        log_mel = np.log(energies + 1e-9)
        return dct(log_mel, type=2, norm="ortho")[:n_mfcc]
