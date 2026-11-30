"""ctypes bridge to the native C++17 emotion & signal processing engine."""

from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EMOTION_ORDER = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def _load_library() -> Optional[ctypes.CDLL]:
    repo_root = Path(__file__).resolve().parents[2]
    cpp_dir = repo_root / "cpp_engine"
    lib_name = "libemotisense.dylib" if platform.system() == "Darwin" else "libemotisense.so"
    lib_path = cpp_dir / lib_name
    if not lib_path.exists():
        return None

    lib = ctypes.CDLL(str(lib_path))

    lib.engine_version.argtypes = []
    lib.engine_version.restype = ctypes.c_char_p

    c_double_p = ctypes.POINTER(ctypes.c_double)
    lib.fuse_emotions.argtypes = [
        c_double_p, ctypes.c_double,
        c_double_p, ctypes.c_double,
        c_double_p, ctypes.c_double,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.fuse_emotions.restype = ctypes.c_int

    lib.extract_audio_features.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        c_double_p,
        c_double_p,
    ]
    lib.extract_audio_features.restype = None

    lib.compute_image_stats.argtypes = [
        ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_int,
        c_double_p,
        c_double_p,
    ]
    lib.compute_image_stats.restype = None

    return lib


_LIB = _load_library()


def is_cpp_available() -> bool:
    return _LIB is not None


def get_engine_version() -> str:
    if _LIB is None:
        return "Python-Fallback"
    return _LIB.engine_version().decode("utf-8")


def _dict_to_c_array(probs: Optional[Dict[str, float]]):
    if not probs:
        return None
    arr = (ctypes.c_double * 7)(*[float(probs.get(k, 0.0)) for k in EMOTION_ORDER])
    return arr


def fuse_emotions_cpp(
    text_probs: Optional[Dict[str, float]] = None,
    text_weight: float = 0.0,
    audio_probs: Optional[Dict[str, float]] = None,
    audio_weight: float = 0.0,
    video_probs: Optional[Dict[str, float]] = None,
    video_weight: float = 0.0,
) -> Tuple[str, float, Dict[str, float], float, float]:
    """Fuse multimodal emotion probabilities using the C++17 engine.

    Returns (dominant_emotion, confidence, probs_dict, valence, arousal).
    """
    if _LIB is None:
        # Pure Python fallback
        combined = {k: 0.0 for k in EMOTION_ORDER}
        total_w = 0.0
        for probs, w in ((text_probs, text_weight), (audio_probs, audio_weight), (video_probs, video_weight)):
            if probs and w > 0:
                total_w += w
                for k in EMOTION_ORDER:
                    combined[k] += float(probs.get(k, 0.0)) * w
        if total_w <= 0:
            combined["neutral"] = 1.0
            return "neutral", 1.0, combined, 0.0, 0.2
        s = sum(combined.values()) or 1.0
        for k in EMOTION_ORDER:
            combined[k] /= s
        dom = max(EMOTION_ORDER, key=lambda k: combined[k])
        return dom, combined[dom], combined, 0.0, 0.5

    t_arr = _dict_to_c_array(text_probs)
    a_arr = _dict_to_c_array(audio_probs)
    v_arr = _dict_to_c_array(video_probs)

    out_arr = (ctypes.c_double * 7)()
    conf = ctypes.c_double()
    val = ctypes.c_double()
    aro = ctypes.c_double()

    idx = _LIB.fuse_emotions(
        t_arr, ctypes.c_double(text_weight),
        a_arr, ctypes.c_double(audio_weight),
        v_arr, ctypes.c_double(video_weight),
        out_arr,
        ctypes.byref(conf),
        ctypes.byref(val),
        ctypes.byref(aro),
    )
    probs_dict = {EMOTION_ORDER[i]: float(out_arr[i]) for i in range(7)}
    dom = EMOTION_ORDER[idx] if 0 <= idx < 7 else "neutral"
    return dom, float(conf.value), probs_dict, float(val.value), float(aro.value)


def extract_audio_features_cpp(samples: List[float]) -> Tuple[float, float]:
    """Return (rms_energy, zero_crossing_rate) computed in C++."""
    if _LIB is None or not samples:
        return 0.0, 0.0
    n = len(samples)
    arr = (ctypes.c_float * n)(*samples)
    rms = ctypes.c_double()
    zcr = ctypes.c_double()
    _LIB.extract_audio_features(arr, ctypes.c_int(n), ctypes.byref(rms), ctypes.byref(zcr))
    return float(rms.value), float(zcr.value)


def compute_image_stats_cpp(gray_bytes: bytes) -> Tuple[float, float]:
    """Return (mean_brightness, contrast_std) computed in C++."""
    if _LIB is None or not gray_bytes:
        return 0.0, 0.0
    n = len(gray_bytes)
    arr = (ctypes.c_ubyte * n).from_buffer_copy(gray_bytes)
    mean = ctypes.c_double()
    std = ctypes.c_double()
    _LIB.compute_image_stats(arr, ctypes.c_int(n), ctypes.byref(mean), ctypes.byref(std))
    return float(mean.value), float(std.value)
