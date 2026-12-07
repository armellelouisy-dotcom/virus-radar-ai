# ==========================================
# Stage 1: Build dependencies and application
# ==========================================
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

ENV UV_FROZEN=1 \
    UV_NO_DEV=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install dependencies first (Docker layer caching)
COPY pyproject.toml uv.lock README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# Copy application
COPY src/ src/
COPY api/ api/
RUN mkdir models
RUN mkdir encoders

# Install the project
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-editable


# ==========================================
# Stage 2: Minimal production image
# ==========================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Copy only the required runtime files
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/api /app/api
COPY --from=builder /app/src /app/src

# Uncomment if your model is included in the image
COPY --from=builder /app/models /app/models
COPY --from=builder /app/encoders /app/encoders

EXPOSE 8080

CMD ["uvicorn", "api.fast:app", "--host", "0.0.0.0", "--port", "8080"]
