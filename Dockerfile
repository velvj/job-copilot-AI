FROM python:3.12-slim

# uv binary, pinned to the same version as your laptop (0.13.10)
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

# a normal (non-root) user that owns and runs the app
RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN chown app:app /app
USER app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/app/.hf \
    ANONYMIZED_TELEMETRY=False \
    PYTHONUNBUFFERED=1

# 1) dependencies first: this layer is cached until pyproject.toml / uv.lock change
COPY --chown=app:app pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2) app code + data, then build the vector index (also downloads the embedding model into the image)
COPY --chown=app:app . .
RUN uv run --no-sync python -m rag.ingest

# 3) at runtime: no Hugging Face network calls, the model is already inside
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]