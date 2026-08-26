"""Audio understanding: Whisper adapter with metadata-passthrough fallback."""

from __future__ import annotations

import hashlib
import logging

import numpy as np

from kairos.core.interfaces import Encoder
from kairos.understanding.models import weights_enabled

log = logging.getLogger("kairos.understanding.audio")


class AudioEncoder(Encoder):
    """Deterministic metadata-derived encoder for audio events.

    Real deployments swap in :class:`WhisperAudioEncoder`; this keeps the
    pipeline functional (and tests hermetic) without model weights.
    """

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, payload: dict) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        duration = float(payload.get("duration_s", 0.0))
        vec[0] = float(np.tanh(duration / 300.0))
        vec[1] = float(payload.get("sample_rate", 16000)) / 48000.0
        seed = payload.get("url") or payload.get("id") or ""
        digest = hashlib.sha256(str(seed).encode("utf-8")).digest()
        for i, byte in enumerate(digest):
            vec[(i * 7) % self._dim] += byte / 255.0 - 0.5
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()


class WhisperAudioEncoder(Encoder):
    """Whisper-backed encoder; requires ``pip install "kairos[torch]"``."""

    def __init__(self, model_name: str = "openai/whisper-small") -> None:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised via fallback
            raise RuntimeError(
                'transformers+torch not installed; pip install "kairos[torch]" '
                "or use AudioEncoder"
            ) from exc
        raise RuntimeError(  # pragma: no cover - wiring deferred to a real deployment
            "WhisperAudioEncoder requires model weights; configure model_path and "
            "replace this stub in a deployment profile"
        )

    @property
    def dim(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def encode(self, payload: dict) -> list[float]:  # pragma: no cover
        raise NotImplementedError


def build_audio_encoder(dim: int = 128) -> Encoder:
    """Whisper when opted in (``KAIROS_ENABLE_WHISPER=1``), metadata encoder otherwise."""
    if weights_enabled("WHISPER"):
        try:
            return WhisperAudioEncoder()
        except Exception as exc:
            log.warning("Whisper failed to load (%s); using metadata audio encoder", exc)
    return AudioEncoder(dim)
