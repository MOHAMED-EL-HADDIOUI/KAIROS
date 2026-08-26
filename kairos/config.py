"""Runtime configuration.

Everything is driven by environment variables (12-factor) with sensible
defaults so that `import kairos` works on a bare machine with no services
running. The single most important switch is ``KAIROS_BACKEND``:

* ``memory`` (default) — in-process backends, zero dependencies, fully
  deterministic. Used by the test-suite and the offline demo.
* ``docker`` — talks to the real stack brought up by ``docker compose up``
  (Kafka, Neo4j, Qdrant, Redis). Requires the matching optional extras.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum


class Backend(str, Enum):
    MEMORY = "memory"
    DOCKER = "docker"


class LLMProvider(str, Enum):
    MOCK = "mock"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    """Central settings object, populated from the environment."""

    # --- global ---------------------------------------------------------
    backend: Backend = Backend.MEMORY
    seed: int = 1337
    log_level: str = "INFO"

    # --- LLM ------------------------------------------------------------
    llm_provider: LLMProvider = LLMProvider.MOCK
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-4-5-20251001"
    llm_timeout: float = 60.0

    # --- streams --------------------------------------------------------
    kafka_bootstrap: str = "localhost:9092"
    kafka_prefix: str = "kairos"

    # --- stores ---------------------------------------------------------
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "kairos"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "kairos_events"
    redis_url: str = "redis://localhost:6379/0"

    # --- ML / simulation --------------------------------------------------
    vector_dim: int = 128
    monte_carlo_runs: int = 2000
    anomaly_window: int = 48
    forecast_horizon: int = 24

    # --- risk engine ------------------------------------------------------
    alert_threshold: float = 0.55
    cascade_max_depth: int = 4

    # --- misc -------------------------------------------------------------
    http_timeout: float = 15.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> Settings:
        s = cls()
        s.backend = Backend(_env("KAIROS_BACKEND", "memory"))
        s.seed = _env_int("KAIROS_SEED", 1337)
        s.log_level = _env("KAIROS_LOG_LEVEL", "INFO")

        s.llm_provider = LLMProvider(_env("KAIROS_LLM", "mock"))
        s.openai_api_key = _env("OPENAI_API_KEY")
        s.openai_base_url = _env("OPENAI_BASE_URL", s.openai_base_url)
        s.openai_model = _env("OPENAI_MODEL", s.openai_model)
        s.anthropic_api_key = _env("ANTHROPIC_API_KEY")
        s.anthropic_model = _env("ANTHROPIC_MODEL", s.anthropic_model)
        s.llm_timeout = _env_float("KAIROS_LLM_TIMEOUT", 60.0)

        s.kafka_bootstrap = _env("KAFKA_BOOTSTRAP", s.kafka_bootstrap)
        s.kafka_prefix = _env("KAFKA_PREFIX", s.kafka_prefix)
        s.neo4j_uri = _env("NEO4J_URI", s.neo4j_uri)
        s.neo4j_user = _env("NEO4J_USER", s.neo4j_user)
        s.neo4j_password = _env("NEO4J_PASSWORD", s.neo4j_password)
        s.qdrant_url = _env("QDRANT_URL", s.qdrant_url)
        s.qdrant_collection = _env("QDRANT_COLLECTION", s.qdrant_collection)
        s.redis_url = _env("REDIS_URL", s.redis_url)

        s.vector_dim = _env_int("KAIROS_VECTOR_DIM", 128)
        s.monte_carlo_runs = _env_int("KAIROS_MC_RUNS", 2000)
        s.anomaly_window = _env_int("KAIROS_ANOMALY_WINDOW", 48)
        s.forecast_horizon = _env_int("KAIROS_FORECAST_HORIZON", 24)
        s.alert_threshold = _env_float("KAIROS_ALERT_THRESHOLD", 0.55)
        s.cascade_max_depth = _env_int("KAIROS_CASCADE_DEPTH", 4)
        s.http_timeout = _env_float("KAIROS_HTTP_TIMEOUT", 15.0)
        return s


_global: Settings | None = None


def get_settings() -> Settings:
    """Return (and lazily create) the process-wide settings object."""
    global _global
    if _global is None:
        _global = Settings.from_env()
    return _global


def override_settings(settings: Settings) -> None:
    """Replace the global settings (used by tests and the orchestrator)."""
    global _global
    _global = settings
