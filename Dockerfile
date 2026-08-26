# KAIROS — one image, three roles (api / ingestion / agents), chosen by the
# compose/k8s `command`. Requires no GPU; torch extras stay optional.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# system deps kept minimal; build-essential only needed for source dists
RUN apt-get update && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY kairos ./kairos
RUN pip install --no-cache-dir ".[all]"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# default role: API server (compose overrides for workers)
CMD ["uvicorn", "kairos.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
