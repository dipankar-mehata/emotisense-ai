"""Real-time CPU facial emotion recognition using YuNet landmarks + calibrated FERPlus ONNX."""

from __future__ import annotations

import base64
import logging
import math
import time
from dataclasses import dataclass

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
    [2.15, 0.35, -0.45, 1.45, -0.35, -1.65, -1.35, -1.40], dtype=np.float32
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
    cue: str = ""


class VideoEmotionAnalyzer:
    """Detects faces, aligns via eye landmarks, normalizes lighting, and predicts 7 emotions."""

    def __init__(self) -> None:
        self._fer_session = None
        self._fer_input_name: str | None = None
        self._yunet = None
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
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
                self._engine_name = "ferplus-onnx-calibrated"
                logger.info("Loaded FERPlus ONNX model (%s)", FERPLUS_MODEL_PATH.name)
            except Exception as exc:
                logger.warning("Failed to load FERPlus ONNX: %s", exc)

        if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size > 10_000:
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(YUNET_MODEL_PATH), "", (320, 240), 0.60, 0.3, 5000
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

        return self.analyze_bgr_frame(frame, baseline_logits=baseline_logits, start_time=t0)

    def analyze_bgr_frame(
        self,
        frame: np.ndarray,
        baseline_logits: np.ndarray | None = None,
        start_time: float | None = None,
    ) -> VideoEmotionResult:
        t0 = start_time or time.perf_counter()
        h, w = frame.shape[:2]
        detection = self._detect_primary_face(frame)

        if detection is None:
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
        x, y, fw, fh = face_box

        aligned_gray, smile_ratio = self._extract_aligned_face(frame, face_box, landmarks)
        raw_logits: list[float] | None = None

        if self._fer_session is not None and self._fer_input_name is not None:
            scores, raw_logits = self._predict_ferplus(
                aligned_gray, baseline_logits=baseline_logits, smile_ratio=smile_ratio
            )
        else:
            scores = self._predict_heuristic(aligned_gray)

        dominant = max(scores, key=lambda k: scores[k])
        sorted_probs = sorted(scores.values(), reverse=True)
        margin = sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
        confidence = min(0.97, max(0.40, 0.45 + 0.50 * sorted_probs[0] + 0.25 * margin))

        cue = ""
        if dominant == "happy" and smile_ratio > 0.72:
            cue = "Smile + positive facial expression"
        elif dominant != "neutral":
            cue = f"Facial expression: {dominant}"

        norm_bbox = {
            "x": round(x / max(w, 1), 4),
            "y": round(y / max(h, 1), 4),
            "w": round(fw / max(w, 1), 4),
            "h": round(fh / max(h, 1), 4),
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
            cue=cue,
        )

    def _detect_primary_face(
        self, frame: np.ndarray
    ) -> tuple[tuple[int, int, int, int], np.ndarray | None] | None:
        h, w = frame.shape[:2]
        if self._yunet is not None:
            try:
                self._yunet.setInputSize((w, h))
                _, faces = self._yunet.detect(frame)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda f: float(f[2] * f[3]))
                    bx, by, bw, bh = int(best[0]), int(best[1]), int(best[2]), int(best[3])
                    if bw > 16 and bh > 16:
                        box = (max(0, bx), max(0, by), min(w - bx, bw), min(h - by, bh))
                        return box, best
            except Exception:
                pass

        if self._haar is None:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces_haar = self._haar.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=4, minSize=(40, 40)
        )
        if len(faces_haar) == 0:
            return None
        best_haar = max(faces_haar, key=lambda r: int(r[2] * r[3]))
        return (int(best_haar[0]), int(best_haar[1]), int(best_haar[2]), int(best_haar[3])), None

    def _extract_aligned_face(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        landmarks: np.ndarray | None,
    ) -> tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        x, y, fw, fh = box
        smile_ratio = 0.0
        working = frame

        if landmarks is not None and len(landmarks) >= 14:
            re_x, re_y = float(landmarks[4]), float(landmarks[5])
            le_x, le_y = float(landmarks[6]), float(landmarks[7])
            rm_x, rm_y = float(landmarks[10]), float(landmarks[11])
            lm_x, lm_y = float(landmarks[12]), float(landmarks[13])

            eye_dist = math.hypot(le_x - re_x, le_y - re_y)
            mouth_width = math.hypot(lm_x - rm_x, lm_y - rm_y)
            if eye_dist > 4.0:
                smile_ratio = mouth_width / eye_dist

            angle = math.degrees(math.atan2(le_y - re_y, le_x - re_x))
            if 2.0 < abs(angle) < 35.0:
                center = ((re_x + le_x) / 2.0, (re_y + le_y) / 2.0)
                rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                working = cv2.warpAffine(frame, rot_mat, (w, h), flags=cv2.INTER_LINEAR)

        side = int(max(fw, fh) * 1.04)
        cx = x + fw // 2
        cy = y + fh // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, cx + side // 2)
        y2 = min(h, cy + side // 2)

        roi = working[y1:y2, x1:x2]
        if roi.size == 0:
            roi = frame[max(0, y) : min(h, y + fh), max(0, x) : min(w, x + fw)]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)
        return gray, smile_ratio

    def _predict_ferplus(
        self,
        gray_face: np.ndarray,
        baseline_logits: np.ndarray | None = None,
        smile_ratio: float = 0.0,
    ) -> tuple[dict[str, float], list[float]]:
        resized = cv2.resize(gray_face, (64, 64), interpolation=cv2.INTER_AREA)
        inp = resized.astype(np.float32)[np.newaxis, np.newaxis, :, :]
        raw_logits = self._fer_session.run(None, {self._fer_input_name: inp})[0][0].astype(np.float32)

        if baseline_logits is not None and baseline_logits.shape == (8,):
            calibrated = raw_logits - 0.78 * baseline_logits
            calibrated[0] += 0.65
        else:
            calibrated = raw_logits - _FERPLUS_PRIOR_BIAS

        if smile_ratio > 0.78:
            calibrated[1] += min(1.1, (smile_ratio - 0.78) * 4.5)

        scaled = calibrated / 0.85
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

    def _predict_heuristic(self, gray_face: np.ndarray) -> dict[str, float]:
        roi = cv2.resize(gray_face, (96, 96))
        smiles = (
            self._smile_cascade.detectMultiScale(
                roi[45:, :], scaleFactor=1.4, minNeighbors=10, minSize=(18, 10)
            )
            if self._smile_cascade is not None
            else ()
        )
        upper_var = float(np.std(roi[:42, :]))
        mouth_var = float(np.std(roi[55:, :]))

        scores = {e: 0.05 for e in EMOTIONS}
        if len(smiles) > 0:
            scores["happy"] = 0.68
            scores["neutral"] = 0.16
        elif upper_var > 48 and mouth_var > 45:
            scores["surprised"] = 0.45
            scores["neutral"] = 0.30
        else:
            scores["neutral"] = 0.65
        total = sum(scores.values())
        return {e: round(scores[e] / total, 4) for e in EMOTIONS}
