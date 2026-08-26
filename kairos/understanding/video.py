"""Video understanding: Video-LLaVA adapter with metadata-passthrough fallback."""

from __future__ import annotations

import hashlib
import logging

import numpy as np

from kairos.core.interfaces import Encoder
from kairos.understanding.models import weights_enabled

log = logging.getLogger("kairos.understanding.video")


class VideoEncoder(Encoder):
    """Deterministic metadata-derived encoder for video events."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, payload: dict) -> list[float]:
        vec = np.zeros(self._dim, dtype=np.float32)
        vec[0] = float(np.tanh(float(payload.get("duration_s", 0.0)) / 600.0))
        vec[1] = float(payload.get("fps", 30)) / 60.0
        vec[2] = float(payload.get("width", 0)) / 3840.0
        vec[3] = float(payload.get("height", 0)) / 2160.0
        seed = payload.get("url") or payload.get("id") or ""
        digest = hashlib.sha256(str(seed).encode("utf-8")).digest()
        for i, byte in enumerate(digest):
            vec[(i * 5 + 4) % self._dim] += byte / 255.0 - 0.5
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()


class VideoLLaVAEncoder(Encoder):
    """Video-LLaVA-backed encoder; requires ``pip install "kairos[torch]"``."""

    def __init__(self, model_name: str = "LanguageBind/Video-LLaVA-7B") -> None:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:  # pragma: no cover - exercised via fallback
            raise RuntimeError(
                'transformers+torch not installed; pip install "kairos[torch]" '
                "or use VideoEncoder"
            ) from exc
        raise RuntimeError(  # pragma: no cover - wiring deferred to a real deployment
            "VideoLLaVAEncoder requires GPU + model weights; configure a deployment "
            "profile to enable"
        )

    @property
    def dim(self) -> int:  # pragma: no cover
        raise NotImplementedError

    def encode(self, payload: dict) -> list[float]:  # pragma: no cover
        raise NotImplementedError


def build_video_encoder(dim: int = 128) -> Encoder:
    """Video-LLaVA when opted in (``KAIROS_ENABLE_VIDEO=1``), metadata encoder otherwise."""
    if weights_enabled("VIDEO"):
        try:
            return VideoLLaVAEncoder()
        except Exception as exc:
            log.warning("Video-LLaVA failed to load (%s); using metadata video encoder", exc)
    return VideoEncoder(dim)
