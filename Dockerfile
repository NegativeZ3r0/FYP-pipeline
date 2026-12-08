# syntax=docker/dockerfile:1
# Multi-stage CPU-only container for Agentic SAST (Joern 2.0.x + FastVulnGNN + Gemini 3.8 Flash)

# ---------------------------------------------------------------------------
# Stage 1: Fetch Joern 2.0.x CLI
# ---------------------------------------------------------------------------
FROM debian:trixie-slim AS joern-fetcher

ARG JOERN_VERSION=v2.0.448

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/joern
RUN curl -fsSL "https://github.com/joernio/joern/releases/download/${JOERN_VERSION}/joern-cli.zip" -o joern-cli.zip \
    && unzip -q joern-cli.zip \
    && rm -f joern-cli.zip \
    && chmod +x /opt/joern/joern-cli/joern /opt/joern/joern-cli/joern-parse

# ---------------------------------------------------------------------------
# Stage 2: Build Python virtual environment (CPU-only PyTorch + PyG + Gemini)
# ---------------------------------------------------------------------------
FROM python:3.11-slim-trixie AS python-builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu \
    && pip install \
        "torch-geometric>=2.5.0" \
        "google-genai>=1.10.0" \
        "pydantic>=2.6.0" \
        "requests>=2.31.0" \
        "numpy>=1.26.0" \
        "pytest>=8.0.0"

# ---------------------------------------------------------------------------
# Stage 3: Minimal Runtime Image (OpenJDK 21 Headless + Joern + Python Venv)
# ---------------------------------------------------------------------------
FROM python:3.11-slim-trixie AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app/src" \
    PATH="/opt/venv/bin:/opt/joern/joern-cli:${PATH}" \
    JAVA_OPTS="-Xmx2g" \
    MODEL_PATH="/app/models/best_model.pt" \
    JOERN_SCRIPT_PATH="/app/joern/export_pr_cpgs.sc"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        openjdk-21-jre-headless \
        ripgrep \
    && rm -rf /var/lib/apt/lists/*

COPY --from=joern-fetcher /opt/joern/joern-cli /opt/joern/joern-cli
COPY --from=python-builder /opt/venv /opt/venv

WORKDIR /app
COPY src/ /app/src/
COPY joern/ /app/joern/
COPY models/ /app/models/
COPY tests/ /app/tests/

# Create non-root user for secure CI execution
RUN groupadd --gid 10001 sast \
    && useradd --uid 10001 --gid sast --create-home --shell /bin/bash sast \
    && chown -R sast:sast /app \
    && git config --system --add safe.directory '*'

USER sast

ENTRYPOINT ["python", "-m", "agentic_sast.cli"]
