"""Real-time CPU facial detection & emotion recognition (YuNet + CLAHE + TTA FERPlus ONNX)."""

from __future__ import annotations

import base64
import logging
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import (
    EMOTIONS,
    FERPLUS_MODEL_PATH,
    YUNET_MODEL_PATH,
    uniform_distribution,
)

logger = logging.getLogger("emotisense.video")

# Measured flat-image logit bias of emotion-ferplus-8.onnx:
# [neutral, happiness, surprise, sadness, anger, disgust, fear, contempt]
_FERPLUS_PRIOR_BIAS = np.array(
    [2.10, 0.30, -0.45, 1.40, -0.35, -1.60, -1.35, -1.40], dtype=np.float32
)


@dataclass
class VideoEmotionResult:
    face_detected: bool
    bbox: dict[str, float] | None
    scores: dict[str, float]
    dominant: str
    confidence: float
    inference_ms: float
    engine: str
    raw_logits: list[float] | None = None
    smile_ratio: float = 0.0
    mouth_lift: float = 0.0
    cue: str = ""


@dataclass
class VideoSessionTracker:
    """Per-session temporal face tracker & multi-frame neutral baseline state."""

    smooth_bbox: tuple[float, float, float, float] | None = None
    smooth_logits: np.ndarray | None = None
    baseline_logits: np.ndarray | None = None
    baseline_smile: float | None = None
    baseline_lift: float | None = None
    _calib_samples: list[tuple[np.ndarray, float, float]] = field(default_factory=list)
    calib_remaining: int = 0

    def start_calibration(self, frames: int = 5) -> None:
        self._calib_samples.clear()
        self.calib_remaining = max(1, frames)

    def push_calibration_sample(
        self, raw_logits: list[float] | None, smile_ratio: float, mouth_lift: float
    ) -> bool:
        if self.calib_remaining <= 0 or not raw_logits or len(raw_logits) != 8:
            return False
        self._calib_samples.append(
            (np.array(raw_logits, dtype=np.float32), float(smile_ratio), float(mouth_lift))
        )
        self.calib_remaining -= 1
        if self.calib_remaining == 0 or len(self._calib_samples) >= 1:
            logits_stack = np.stack([s[0] for s in self._calib_samples], axis=0)
            self.baseline_logits = np.mean(logits_stack, axis=0).astype(np.float32)
            smiles = [s[1] for s in self._calib_samples if s[1] > 0.1]
            lifts = [s[2] for s in self._calib_samples if s[2] > 0.1]
            if smiles:
                self.baseline_smile = float(np.mean(smiles))
            if lifts:
                self.baseline_lift = float(np.mean(lifts))
        return self.calib_remaining == 0

    def reset(self) -> None:
        self.smooth_bbox = None
        self.smooth_logits = None
        self.baseline_logits = None
        self.baseline_smile = None
        self.baseline_lift = None
        self._calib_samples.clear()
        self.calib_remaining = 0


class VideoEmotionAnalyzer:
    """Detects faces (low-light adaptive), aligns eyes, runs TTA FERPlus ONNX across 7 emotions."""

    def __init__(self) -> None:
        self._fer_session = None
        self._fer_input_name: str | None = None
        self._yunet = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is not None and hasattr(cv2, "data"):
            self._haar = cascade_cls(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self._smile_cascade = cascade_cls(
                cv2.data.haarcascades + "haarcascade_smile.xml"
            )
        else:
            self._haar = None
            self._smile_cascade = None
        self._engine_name = "opencv-heuristic"
        self._load_models()

    def _load_models(self) -> None:
        if FERPLUS_MODEL_PATH.exists() and FERPLUS_MODEL_PATH.stat().st_size > 10_000:
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                self._fer_session = ort.InferenceSession(
                    str(FERPLUS_MODEL_PATH),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._fer_input_name = self._fer_session.get_inputs()[0].name
                self._engine_name = "ferplus-onnx-tta-calibrated"
                logger.info("Loaded FERPlus ONNX model (%s)", FERPLUS_MODEL_PATH.name)
            except Exception as exc:
                logger.warning("Failed to load FERPlus ONNX: %s", exc)

        if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size > 10_000:
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(YUNET_MODEL_PATH), "", (320, 240), 0.55, 0.3, 5000
                )
                logger.info("Loaded YuNet face detector (%s)", YUNET_MODEL_PATH.name)
            except Exception as exc:
                logger.warning("Failed to load YuNet face detector: %s", exc)

    def reload_models(self) -> None:
        self._load_models()

    def analyze_base64_frame(
        self,
        data_url_or_b64: str,
        baseline_logits: np.ndarray | None = None,
        tracker: VideoSessionTracker | None = None,
    ) -> VideoEmotionResult:
        t0 = time.perf_counter()
        raw_b64 = data_url_or_b64.split(",", 1)[-1] if "," in data_url_or_b64 else data_url_or_b64
        try:
            img_bytes = base64.b64decode(raw_b64)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            frame = None

        if frame is None or frame.size == 0:
            return VideoEmotionResult(
                face_detected=False,
                bbox=None,
                scores=uniform_distribution(),
                dominant="neutral",
                confidence=0.0,
                inference_ms=round((time.perf_counter() - t0) * 1000, 2),
                engine=self._engine_name,
            )

        return self.analyze_bgr_frame(
            frame,
            baseline_logits=baseline_logits,
            tracker=tracker,
            start_time=t0,
        )

    def analyze_bgr_frame(
        self,
        frame: np.ndarray,
        baseline_logits: np.ndarray | None = None,
        tracker: VideoSessionTracker | None = None,
        start_time: float | None = None,
    ) -> VideoEmotionResult:
        t0 = start_time or time.perf_counter()
        h, w = frame.shape[:2]
        detection = self._detect_primary_face(frame, tracker=tracker)

        if detection is None:
            if tracker is not None:
                tracker.smooth_bbox = None
            return VideoEmotionResult(
                face_detected=False,
                bbox=None,
                scores=uniform_distribution(),
                dominant="neutral",
                confidence=0.0,
                inference_ms=round((time.perf_counter() - t0) * 1000, 2),
                engine=self._engine_name,
            )

        face_box, landmarks = detection
        aligned_gray, smile_ratio, mouth_lift = self._extract_aligned_face(
            frame, face_box, landmarks
        )
        raw_logits: list[float] | None = None

        effective_baseline = (
            tracker.baseline_logits
            if (tracker is not None and tracker.baseline_logits is not None)
            else baseline_logits
        )
        base_smile = tracker.baseline_smile if tracker is not None else None
        base_lift = tracker.baseline_lift if tracker is not None else None

        if self._fer_session is not None and self._fer_input_name is not None:
            scores, raw_logits = self._predict_ferplus(
                aligned_gray,
                baseline_logits=effective_baseline,
                smile_ratio=smile_ratio,
                mouth_lift=mouth_lift,
                baseline_smile=base_smile,
                baseline_lift=base_lift,
                tracker=tracker,
            )
        else:
            scores = self._predict_heuristic(aligned_gray, smile_ratio=smile_ratio)

        dominant = max(scores, key=lambda k: scores[k])
        sorted_probs = sorted(scores.values(), reverse=True)
        margin = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
        confidence = min(0.97, max(0.42, 0.44 + 0.52 * sorted_probs[0] + 0.28 * margin))

        cue = ""
        if dominant == "happy" and (
            smile_ratio > 0.72 or (base_smile and smile_ratio > base_smile + 0.06)
        ):
            cue = "Warm smile detected"
        elif dominant == "sad" and base_lift and mouth_lift > base_lift + 0.05:
            cue = "Subdued facial expression"
        elif dominant != "neutral":
            cue = f"Facial expression: {dominant}"

        x, y, fw, fh = face_box
        norm_x = x / max(w, 1)
        norm_y = y / max(h, 1)
        norm_w = fw / max(w, 1)
        norm_h = fh / max(h, 1)

        if tracker is not None:
            if tracker.smooth_bbox is None:
                tracker.smooth_bbox = (norm_x, norm_y, norm_w, norm_h)
            else:
                px, py, pw, ph = tracker.smooth_bbox
                jump = math.hypot(norm_x - px, norm_y - py)
                alpha = 0.72 if jump > 0.06 else 0.45
                norm_x = alpha * norm_x + (1.0 - alpha) * px
                norm_y = alpha * norm_y + (1.0 - alpha) * py
                norm_w = alpha * norm_w + (1.0 - alpha) * pw
                norm_h = alpha * norm_h + (1.0 - alpha) * ph
                tracker.smooth_bbox = (norm_x, norm_y, norm_w, norm_h)

        norm_bbox = {
            "x": round(norm_x, 4),
            "y": round(norm_y, 4),
            "w": round(norm_w, 4),
            "h": round(norm_h, 4),
        }
        return VideoEmotionResult(
            face_detected=True,
            bbox=norm_bbox,
            scores=scores,
            dominant=dominant,
            confidence=round(confidence, 4),
            inference_ms=round((time.perf_counter() - t0) * 1000, 2),
            engine=self._engine_name,
            raw_logits=raw_logits,
            smile_ratio=round(smile_ratio, 3),
            mouth_lift=round(mouth_lift, 3),
            cue=cue,
        )

    def _detect_primary_face(
        self, frame: np.ndarray, tracker: VideoSessionTracker | None = None
    ) -> tuple[tuple[int, int, int, int], np.ndarray | None] | None:
        h, w = frame.shape[:2]
        if self._yunet is not None:
            hit = self._run_yunet(frame, w, h)
            if hit is not None:
                return hit

            # Low-light / backlit recovery: gamma brighten (if dim) + Y-channel CLAHE, then retry YuNet
            try:
                ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
                mean_luma = float(np.mean(ycrcb[:, :, 0]))
                if mean_luma < 95.0:
                    lut = np.array(
                        [min(255, int(((i / 255.0) ** 0.72) * 255.0)) for i in range(256)],
                        dtype=np.uint8,
                    )
                    ycrcb[:, :, 0] = cv2.LUT(ycrcb[:, :, 0], lut)
                ycrcb[:, :, 0] = self._clahe.apply(ycrcb[:, :, 0])
                enhanced = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
                hit = self._run_yunet(enhanced, w, h)
                if hit is not None:
                    return hit
            except Exception:
                pass

            # Temporal ROI recovery: if full-frame YuNet missed a distant/moving face, zoom into prior bbox
            if tracker is not None and tracker.smooth_bbox is not None:
                px, py, pw, ph = tracker.smooth_bbox
                rx1 = max(0, int((px - 0.35 * pw) * w))
                ry1 = max(0, int((py - 0.35 * ph) * h))
                rx2 = min(w, int((px + 1.35 * pw) * w))
                ry2 = min(h, int((py + 1.35 * ph) * h))
                if rx2 - rx1 > 40 and ry2 - ry1 > 40:
                    roi = frame[ry1:ry2, rx1:rx2]
                    scale = 1.5
                    up = cv2.resize(roi, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                    up_h, up_w = up.shape[:2]
                    roi_hit = self._run_yunet(up, up_w, up_h)
                    if roi_hit is not None:
                        (bx, by, bw, bh), lm = roi_hit
                        mapped_box = (
                            max(0, int(rx1 + bx / scale)),
                            max(0, int(ry1 + by / scale)),
                            min(w, max(20, int(bw / scale))),
                            min(h, max(20, int(bh / scale))),
                        )
                        mapped_lm = lm.copy()
                        for idx in range(4, min(14, len(mapped_lm)), 2):
                            mapped_lm[idx] = rx1 + mapped_lm[idx] / scale
                            mapped_lm[idx + 1] = ry1 + mapped_lm[idx + 1] / scale
                        return mapped_box, mapped_lm

        if self._haar is None:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)
        faces_haar = self._haar.detectMultiScale(
            gray, scaleFactor=1.12, minNeighbors=4, minSize=(36, 36)
        )
        if len(faces_haar) == 0:
            return None
        best_haar = max(faces_haar, key=lambda r: int(r[2] * r[3]))
        return (int(best_haar[0]), int(best_haar[1]), int(best_haar[2]), int(best_haar[3])), None

    def _run_yunet(
        self, img: np.ndarray, w: int, h: int
    ) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
        try:
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(img)
            if faces is not None and len(faces) > 0:
                best = max(
                    faces,
                    key=lambda f: float(f[14] if len(f) > 14 else 0.7) * math.sqrt(max(1.0, float(f[2] * f[3]))),
                )
                bx, by, bw, bh = int(best[0]), int(best[1]), int(best[2]), int(best[3])
                if bw > 20 and bh > 20:
                    box = (max(0, bx), max(0, by), min(w - max(0, bx), bw), min(h - max(0, by), bh))
                    return box, best
        except Exception:
            pass
        return None

    def _extract_aligned_face(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        landmarks: np.ndarray | None,
    ) -> tuple[np.ndarray, float, float]:
        h, w = frame.shape[:2]
        x, y, fw, fh = box
        smile_ratio = 0.0
        mouth_lift = 0.0
        working = frame
        cx = x + fw / 2.0
        cy = y + fh / 2.0

        if landmarks is not None and len(landmarks) >= 14:
            re_x, re_y = float(landmarks[4]), float(landmarks[5])
            le_x, le_y = float(landmarks[6]), float(landmarks[7])
            nose_x, nose_y = float(landmarks[8]), float(landmarks[9])
            rm_x, rm_y = float(landmarks[10]), float(landmarks[11])
            lm_x, lm_y = float(landmarks[12]), float(landmarks[13])

            eye_dist = math.hypot(le_x - re_x, le_y - re_y)
            mouth_width = math.hypot(lm_x - rm_x, lm_y - rm_y)
            mouth_mid_y = (rm_y + lm_y) / 2.0
            if eye_dist > 4.0:
                smile_ratio = mouth_width / eye_dist
                mouth_lift = (mouth_mid_y - nose_y) / eye_dist
                # Landmark-guided centering locks crop onto eyes/nose/mouth
                lm_cx = (re_x + le_x + nose_x + rm_x + lm_x) / 5.0
                lm_cy = ((re_y + le_y) * 0.5 + mouth_mid_y) * 0.5
                cx = 0.45 * cx + 0.55 * lm_cx
                cy = 0.45 * cy + 0.55 * lm_cy

            angle = math.degrees(math.atan2(le_y - re_y, le_x - re_x))
            if 1.5 < abs(angle) < 35.0:
                center = ((re_x + le_x) / 2.0, (re_y + le_y) / 2.0)
                rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                working = cv2.warpAffine(
                    frame, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                # Transform the bounding box center consistently with the rotated face
                tcx = rot_mat[0, 0] * cx + rot_mat[0, 1] * cy + rot_mat[0, 2]
                tcy = rot_mat[1, 0] * cx + rot_mat[1, 1] * cy + rot_mat[1, 2]
                cx, cy = tcx, tcy

        # Slightly tighter square crop reduces hair/background noise for FERPlus
        side = int(max(fw, fh) * 0.96)
        x1 = max(0, int(cx - side / 2))
        y1 = max(0, int(cy - side / 2))
        x2 = min(w, int(cx + side / 2))
        y2 = min(h, int(cy + side / 2))

        roi = working[y1:y2, x1:x2]
        if roi.size == 0:
            roi = frame[max(0, y) : min(h, y + fh), max(0, x) : min(w, x + fw)]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0.45)
        gray = self._clahe.apply(gray)
        return gray, smile_ratio, mouth_lift

    def _predict_ferplus(
        self,
        gray_face: np.ndarray,
        baseline_logits: np.ndarray | None = None,
        smile_ratio: float = 0.0,
        mouth_lift: float = 0.0,
        baseline_smile: float | None = None,
        baseline_lift: float | None = None,
        tracker: VideoSessionTracker | None = None,
    ) -> tuple[dict[str, float], list[float]]:
        resized = cv2.resize(gray_face, (64, 64), interpolation=cv2.INTER_AREA)
        flipped = cv2.flip(resized, 1)

        # 4-view Multi-Scale Test-Time Augmentation (full + 92% center zoom, both mirrored)
        gh, gw = gray_face.shape[:2]
        my, mx = max(1, int(gh * 0.04)), max(1, int(gw * 0.04))
        tight_crop = gray_face[my : gh - my, mx : gw - mx] if gh > 24 and gw > 24 else gray_face
        tight_resized = cv2.resize(tight_crop, (64, 64), interpolation=cv2.INTER_AREA)
        tight_flipped = cv2.flip(tight_resized, 1)

        views = [
            resized.astype(np.float32),
            flipped.astype(np.float32),
            tight_resized.astype(np.float32),
            tight_flipped.astype(np.float32),
        ]
        # FERPlus ONNX model has a fixed batch size of 1, so run each TTA view individually
        logits_list = [
            self._fer_session.run(
                None, {self._fer_input_name: v[np.newaxis, np.newaxis, :, :]}
            )[0][0]
            for v in views
        ]
        raw_logits = (
            0.35 * logits_list[0]
            + 0.35 * logits_list[1]
            + 0.15 * logits_list[2]
            + 0.15 * logits_list[3]
        ).astype(np.float32)

        # Gentle per-session logit smoothing to suppress single-frame blink/noise spikes
        if tracker is not None:
            if tracker.smooth_logits is None:
                tracker.smooth_logits = raw_logits.copy()
            else:
                tracker.smooth_logits = 0.62 * raw_logits + 0.38 * tracker.smooth_logits
            eval_logits = tracker.smooth_logits
        else:
            eval_logits = raw_logits

        if baseline_logits is not None and baseline_logits.shape == (8,):
            calibrated = eval_logits - 0.78 * baseline_logits
            calibrated[0] += 0.65
        else:
            calibrated = eval_logits - _FERPLUS_PRIOR_BIAS

        # Personalized geometric smile & mouth-lift cues from YuNet landmarks
        if baseline_smile is not None and smile_ratio > baseline_smile + 0.055:
            calibrated[1] += min(1.25, (smile_ratio - baseline_smile - 0.03) * 5.0)
        elif smile_ratio > 0.78:
            calibrated[1] += min(1.05, (smile_ratio - 0.78) * 4.2)

        if baseline_lift is not None and mouth_lift > baseline_lift + 0.055:
            # Lowered mouth corners relative to nose baseline
            calibrated[3] += min(0.75, (mouth_lift - baseline_lift - 0.04) * 3.5)

        scaled = calibrated / 0.84
        exp_l = np.exp(scaled - np.max(scaled))
        probs = exp_l / (np.sum(exp_l) + 1e-9)

        raw = {
            "neutral": float(probs[0]),
            "happy": float(probs[1]),
            "surprised": float(probs[2]),
            "sad": float(probs[3]),
            "angry": float(probs[4]) + 0.5 * float(probs[7]),
            "disgusted": float(probs[5]) + 0.5 * float(probs[7]),
            "fearful": float(probs[6]),
        }
        total = sum(raw.values()) or 1.0
        return {e: round(raw[e] / total, 4) for e in EMOTIONS}, [round(float(v), 4) for v in raw_logits]

    def _predict_heuristic(self, gray_face: np.ndarray, smile_ratio: float = 0.0) -> dict[str, float]:
        roi = cv2.resize(gray_face, (96, 96))
        smiles = (
            self._smile_cascade.detectMultiScale(
                roi[45:, :], scaleFactor=1.35, minNeighbors=9, minSize=(18, 10)
            )
            if self._smile_cascade is not None
            else ()
        )
        upper_var = float(np.std(roi[:42, :]))
        mouth_var = float(np.std(roi[55:, :]))

        scores = {e: 0.05 for e in EMOTIONS}
        if len(smiles) > 0 or smile_ratio > 0.80:
            scores["happy"] = 0.68
            scores["neutral"] = 0.16
        elif upper_var > 48 and mouth_var > 45:
            scores["surprised"] = 0.45
            scores["neutral"] = 0.30
        else:
            scores["neutral"] = 0.65
        total = sum(scores.values())
        return {e: round(scores[e] / total, 4) for e in EMOTIONS}
