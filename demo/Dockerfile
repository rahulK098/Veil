# The hosted demo. Build from the repository root:
#   docker build -f demo/Dockerfile -t veil-demo .
#   docker run --rm -p 7860:7860 -e VEIL_HASH_SECRET=... veil-demo
# Port 7860 and user 1000 are what Hugging Face Spaces expects; any container host works.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so a code change doesn't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra demo --no-install-project

COPY src ./src
COPY policies ./policies
COPY demo ./demo
RUN uv sync --frozen --no-dev --extra demo

# The spaCy model, pinned to the same wheel as the locked dev dependency. Installed after the
# last sync, because a sync would remove it (it is not a runtime dependency of the library).
RUN uv pip install --python /app/.venv/bin/python \
    "en-core-web-lg @ https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl"

RUN useradd --create-home --uid 1000 veil
USER veil

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/healthz')"

# --proxy-headers so the rate limit sees the visitor, not the host's proxy.
CMD ["uvicorn", "--factory", "demo.app:create_default_app", "--host", "0.0.0.0", "--port", "7860", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"]
