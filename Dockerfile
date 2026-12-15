# syntax=docker/dockerfile:1
# Telco churn prediction API (TP06).
# Build from the repository root:  docker build -t telco-churn-api:v1 .
#
# Base image: Python 3.12.16 on Debian 13 (trixie) slim, the same Python patch
# release the model was trained with (model_info.json -> training_environment).
# uv 0.13.9 matches the uv that produced uv.lock.
# Both are pinned by tag (readable) and digest (immutable): a re-pushed tag
# cannot silently change what gets built.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /uvx /bin/

# Compile bytecode at build time, copy files out of the cache mount, never
# download a different Python, and keep Python output unbuffered for logs.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Third-party dependencies only, from the lockfile (cached unless the lock changes).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# 2. The project itself (flit needs README.md, declared as the project readme).
COPY README.md ./
COPY telco_churn/ ./telco_churn/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# 3. The exported serving bundle, baked into the image at a fixed path.
#    model_info.json names the artifact by file name only, so the bundle does
#    not depend on where the export script ran. Read-only for everyone.
#    Create the directory first (0755): if COPY creates it, BuildKit applies
#    --chmod to the new directories too, and a 0444 directory cannot be
#    entered by the non-root user (startup then fails with Permission denied).
RUN mkdir -p /app/artifacts/serving
COPY --chmod=0444 artifacts/serving/pipeline.joblib artifacts/serving/model_info.json \
    /app/artifacts/serving/
ENV TELCO_SERVING_DIR=/app/artifacts/serving

# Run as an unprivileged user. Everything under /app stays owned by root;
# the API only needs to read the code, the virtualenv and the bundle.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app

EXPOSE 8000
CMD ["/app/.venv/bin/python", "-m", "uvicorn", "telco_churn.api:app", "--host", "0.0.0.0", "--port", "8000"]
