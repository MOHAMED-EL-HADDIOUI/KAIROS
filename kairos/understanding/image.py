"""Image understanding: CLIP adapter with a deterministic fallback.

The fallback encodes whatever bytes/URL the event carries into a stable
histogram-style vector, so retrieval and dedup keep working without torch.
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np

from kairos.core.interfaces import Encoder
from kairos.understanding.models import weights_enabled

log = logging.getLogger("kairos.understanding.image")


class ImageEncoder(Encoder):
    """Dependency-free image encoder.

    Real pixels go through a byte histogram when raw ``bytes`` are present in
    the payload; otherwise the vector is derived deterministically from the
    payload's URL/size metadata so identical images hash identically.
    """

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, payload: dict) -> list[float]:
        raw = payload.get("bytes")
        if isinstance(raw, (bytes, bytearray)) and raw:
            vec = np.zeros(self._dim, dtype=np.float32)
            for i in range(0, len(raw), max(1, len(raw) // 4096)):
                vec[raw[i] % self._dim] += 1.0
            norm = float(np.linalg.norm(vec))
            return (vec / norm).tolist() if norm > 0 else vec.tolist()

        seed = payload.get("url") or payload.get("id") or str(payload)[:64]
        digest = hashlib.sha256(str(seed).encode("utf-8")).digest()
        # map digest bytes to [-1, 1] — raw bytes reinterpreted as float32 can
        # contain inf/nan and blow up the norm
        raw = np.frombuffer((digest * (self._dim // len(digest) + 1))[: self._dim],
                            dtype=np.uint8)
        vec = (raw.astype(np.float32) - 127.5) / 127.5
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()


class CLIPImageEncoder(Encoder):
    """CLIP-based encoder; requires ``pip install "kairos[torch]"``."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:  # pragma: no cover - exercised via fallback
            raise RuntimeError(
                'transformers+torch not installed; pip install "kairos[torch]" '
                "or use ImageEncoder"
            ) from exc
        self._torch = torch
        self._model = CLIPModel.from_pretrained(model_name)
        self._processor = CLIPProcessor.from_pretrained(model_name)
        self._dim = int(self._model.config.projection_dim)

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, payload: dict) -> list[float]:  # pragma: no cover - needs model
        import io

        from PIL import Image

        raw = payload.get("bytes")
        image = Image.open(io.BytesIO(raw)) if raw else None
        inputs = self._processor(images=image, return_tensors="pt")
        with self._torch.no_grad():
            features = self._model.get_image_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze().tolist()


def build_image_encoder(dim: int = 128) -> Encoder:
    """CLIP when opted in (``KAIROS_ENABLE_CLIP=1``), deterministic encoder otherwise."""
    if weights_enabled("CLIP"):
        try:
            return CLIPImageEncoder()
        except Exception as exc:  # ImportError, OSError (download), ...
            log.warning("CLIP failed to load (%s); using deterministic image encoder", exc)
    return ImageEncoder(dim)
