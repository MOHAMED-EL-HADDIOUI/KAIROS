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

# Run as a non-root user (M-1). The API binds to 0.0.0.0:8000 which is fine
# inside a container — k8s/compose place the network policy outside.
RUN useradd --system --uid 10001 --shell /usr/sbin/nologin kairos && \
    chown -R kairos /app

COPY --chown=kairos:kairos pyproject.toml README.md ./
COPY --chown=kairos:kairos kairos ./kairos
# Production image: install only the runtime extras the API/workers need.
# Development/CI installs `.[all]` separately. L-1.
RUN pip install --no-cache-dir ".[serve,vector,cache,kafka,neo4j]" && \
    pip install --no-cache-dir "requests>=2.28" "networkx>=2.8"

USER kairos

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# default role: API server (compose overrides for workers)
CMD ["uvicorn", "kairos.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
