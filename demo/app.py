"""The hosted demo: paste text, see what each destination is allowed to see.

A thin FastAPI app over ``veil.outcomes.preview``. Every request is a dry run: nothing is
audited, stored or logged (uvicorn's access log records the path, never the body).

Run locally::

    uv run --extra demo uvicorn --factory demo.app:create_default_app --port 7860
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from veil import __version__
from veil.middleware.guard import Guard
from veil.outcomes import ScrubOutcome, preview

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
DEFAULT_POLICY = HERE.parent / "policies" / "default.yaml"

MAX_DEMO_CHARS = 5_000
"""A demo input is a paragraph, not a document; this keeps one request cheap."""

RATE_LIMIT = 30
RATE_WINDOW_SECONDS = 60.0

SECURITY_HEADERS = {
    # No third-party anything: a privacy demo should not send the visitor's text, or even
    # their visit, anywhere else.
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; frame-ancestors 'self' https://huggingface.co "
        "https://*.hf.space; base-uri 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class PreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_DEMO_CHARS)


class PreviewResponse(BaseModel):
    policy: str
    latency_ms: float
    destinations: list[ScrubOutcome]


class RateLimiter:
    """Sliding window per client: at most ``limit`` requests in ``window`` seconds."""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self._limit = limit
        self._window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(client, deque())
            while hits and now - hits[0] >= self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            self._forget_idle(now)
            return True

    def _forget_idle(self, now: float) -> None:
        """Drop clients with no recent hits, so the table can't grow without bound."""
        if len(self._hits) < 10_000:
            return
        idle = [c for c, h in self._hits.items() if not h or now - h[-1] >= self._window]
        for client in idle:
            del self._hits[client]


def create_app(guard: Guard, *, limiter: RateLimiter | None = None) -> FastAPI:
    limiter = limiter or RateLimiter(RATE_LIMIT, RATE_WINDOW_SECONDS)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        guard.warm_up()
        yield
        guard.close()

    app = FastAPI(
        title="Veil demo",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/policy")
    def policy() -> dict[str, Any]:
        return guard.policy.model_dump(mode="json")

    @app.post("/api/preview", response_model=PreviewResponse)
    def run_preview(body: PreviewRequest, request: Request) -> PreviewResponse | JSONResponse:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            return JSONResponse(
                {"detail": f"Too many requests: the demo allows {RATE_LIMIT} a minute."},
                status_code=429,
                headers={"Retry-After": str(int(RATE_WINDOW_SECONDS))},
            )
        started = time.perf_counter()
        result = preview(guard, body.text)
        return PreviewResponse(
            policy=guard.policy.name,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
            destinations=result.destinations,
        )

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def create_default_app() -> FastAPI:
    """The deployed app: the shipped default policy and the real detection engine."""
    policy = Path(os.environ.get("VEIL_POLICY", DEFAULT_POLICY))
    return create_app(Guard.from_policy(policy))
