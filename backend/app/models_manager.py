"""Model downloader and cache manager for ONNX vision models."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

from .config import (
    FERPLUS_MODEL_PATH,
    FERPLUS_MODEL_URL,
    YUNET_MODEL_PATH,
    YUNET_MODEL_URL,
)

logger = logging.getLogger("emotisense.models")


def _download_file(url: str, dest: Path, timeout_sec: float = 30.0) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    try:
        logger.info("Downloading model %s -> %s", url, dest)
        tmp_path = dest.with_suffix(".tmp")
        with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
        tmp_path.replace(dest)
        logger.info("Downloaded %s (%d bytes)", dest.name, dest.stat().st_size)
        return True
    except Exception as exc:
        logger.warning("Could not download %s: %s", dest.name, exc)
        return False


def ensure_models(download_if_missing: bool = True) -> dict[str, bool]:
    """Ensure ONNX models are present locally; returns availability flags."""
    status = {
        "ferplus": FERPLUS_MODEL_PATH.exists() and FERPLUS_MODEL_PATH.stat().st_size > 10_000,
        "yunet": YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size > 10_000,
    }
    if not download_if_missing:
        return status

    if not status["ferplus"]:
        status["ferplus"] = _download_file(FERPLUS_MODEL_URL, FERPLUS_MODEL_PATH)
    if not status["yunet"]:
        status["yunet"] = _download_file(YUNET_MODEL_URL, YUNET_MODEL_PATH)
    return status
