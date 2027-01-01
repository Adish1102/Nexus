# syntax=docker/dockerfile:1
# NEXUS API + SPA image — Phase 10, Task 10.3 (approved Q2 decision).
#
#   docker compose build api    # build (context = repo root, see .dockerignore)
#   docker compose up -d api    # run  -> http://127.0.0.1:8000 (/health, SPA)
#   docker compose stop api     # stop; the neo4j service is independent
#
# The image ships only what the API serves at runtime: src (installed
# editable, so the Path(__file__).parents[3] REPO_ROOT convention resolves
# to /app), models/, decisions/ and the SPA built in stage 1. The
# warehouse stays on the host and Neo4j is a sibling service — both are
# wired in docker-compose.yml, not here.

# --- Stage 1: build the SPA (tsc --noEmit + vite build -> dist/) ---
FROM node:24-bookworm-slim AS spa
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: runtime ---
FROM python:3.11-slim
# Official uv binary, pinned to the version this repo's uv.lock was written with.
COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# Dependency layer first: only pyproject.toml/uv.lock/README.md invalidate it.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Project + artefacts. The second sync installs the project itself (editable),
# so REPO_ROOT keeps resolving to /app and the committed artefacts land where
# /health and the store look for them.
# OpenMP runtime: lightgbm (imported by nexus.ml.churn at API startup)
# dlopens libgomp.so.1, which python:3.11-slim does not ship — observed as
# `OSError: libgomp.so.1` in the Task-10.3 smoke. Placed after the dependency
# layer so the expensive uv sync above stays cache-hit when this line changes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY src ./src
RUN uv sync --frozen --no-dev
COPY models ./models
COPY decisions ./decisions
COPY --from=spa /build/dist ./frontend/dist

EXPOSE 8000
# --host 0.0.0.0: the CLI binds 127.0.0.1 by default (local security
# posture); inside a container that address is unreachable, so the
# containerized run opts into all interfaces explicitly. Auth posture is
# unchanged: no NEXUS_API_TOKEN/NEXUS_JWT_SECRET -> open local dev.
CMD ["python", "-m", "nexus.api", "--host", "0.0.0.0", "--port", "8000"]
