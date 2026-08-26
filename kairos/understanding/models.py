"""Opt-in gate for encoders that pull model weights.

Real encoders (CLIP, Whisper, sentence-transformers, ...) are only
constructed when ``KAIROS_ENABLE_<NAME>`` is truthy, so installing the
``[torch]`` extra never triggers implicit multi-hundred-MB downloads and
the default install stays hermetic (no network, no GPU).

Enable explicitly, e.g.::

    KAIROS_ENABLE_ST=1        # sentence-transformers text embeddings
    KAIROS_ENABLE_CLIP=1      # CLIP image embeddings
    KAIROS_ENABLE_WHISPER=1   # Whisper audio embeddings
    KAIROS_ENABLE_VIDEO=1     # Video-LLaVA video embeddings
"""

from __future__ import annotations

import os

_TRUTHY = {"1", "true", "yes", "on"}


def weights_enabled(name: str) -> bool:
    """True when the deployment opts into weight-backed encoder ``name``."""
    return os.environ.get(f"KAIROS_ENABLE_{name.upper()}", "").strip().lower() in _TRUTHY
