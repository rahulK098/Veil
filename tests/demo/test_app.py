"""The hosted demo app, over HTTP with the regex detector (no spaCy)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from demo.app import MAX_DEMO_CHARS, STATIC, RateLimiter, create_app
from tests.middleware.conftest import FakeDetectionEngine
from veil.audit import MemoryAuditSink
from veil.middleware import Guard
from veil.policy import Hasher, load_policy

ROOT = Path(__file__).resolve().parents[2]
SSN = "536-22-8741"
SAFE = "Hi, I'm Maria Gonzalez (maria@example.com), can you help with my order?"


@pytest.fixture
def sink() -> MemoryAuditSink:
    return MemoryAuditSink()


def _app(sink: MemoryAuditSink, limiter: RateLimiter | None = None) -> TestClient:
    guard = Guard(
        load_policy(ROOT / "policies" / "default.yaml"),
        detection=FakeDetectionEngine(),
        audit_sink=sink,
        hasher=Hasher(b"test-key"),
    )
    return TestClient(create_app(guard, limiter=limiter))


@pytest.fixture
def client(sink: MemoryAuditSink) -> Iterator[TestClient]:
    with _app(sink) as c:
        yield c


def test_preview_answers_for_every_destination(client: TestClient) -> None:
    res = client.post("/api/preview", json={"text": SAFE})
    assert res.status_code == 200
    body = res.json()
    assert body["policy"] == "default"
    assert body["latency_ms"] >= 0
    by_destination = {d["destination"]: d for d in body["destinations"]}
    assert set(by_destination) == {"model", "response", "logs", "vector_store"}
    assert by_destination["model"]["text"] == SAFE
    assert "Maria" not in by_destination["logs"]["text"]


def test_a_block_never_returns_the_text_or_the_value(client: TestClient) -> None:
    res = client.post("/api/preview", json={"text": f"My SSN is {SSN}."})
    assert res.status_code == 200
    assert all(d["blocked"] and d["text"] is None for d in res.json()["destinations"])
    assert SSN not in res.text


def test_the_demo_records_nothing(client: TestClient, sink: MemoryAuditSink) -> None:
    client.post("/api/preview", json={"text": f"My SSN is {SSN}."})
    assert sink.operations == [] and sink.detections == []


@pytest.mark.parametrize("text", ["", "a" * (MAX_DEMO_CHARS + 1)], ids=["empty", "too-long"])
def test_text_outside_the_limits_is_refused(client: TestClient, text: str) -> None:
    assert client.post("/api/preview", json={"text": text}).status_code == 422


def test_requests_past_the_rate_limit_get_429(sink: MemoryAuditSink) -> None:
    with _app(sink, limiter=RateLimiter(2, 60.0)) as c:
        codes = [c.post("/api/preview", json={"text": SAFE}).status_code for _ in range(3)]
        last = c.post("/api/preview", json={"text": SAFE})
    assert codes == [200, 200, 429]
    assert last.headers["retry-after"] == "60"


def test_the_rate_limit_window_slides() -> None:
    now = [0.0]
    limiter = RateLimiter(2, 10.0, clock=lambda: now[0])
    assert limiter.allow("a") and limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")  # per client
    now[0] = 10.0
    assert limiter.allow("a")


def test_idle_clients_are_forgotten() -> None:
    now = [0.0]
    limiter = RateLimiter(1, 1.0, clock=lambda: now[0])
    for i in range(10_000):
        limiter.allow(f"client-{i}")
    now[0] = 5.0
    limiter.allow("late")
    assert len(limiter._hits) == 1


def test_page_policy_and_health(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "Veil demo" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/api/policy").json()["name"] == "default"
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 404  # no API explorer on a public demo
    assert client.head("/").status_code == 200  # uptime checkers send HEAD


def test_every_response_carries_the_security_headers(client: TestClient) -> None:
    for res in (client.get("/"), client.post("/api/preview", json={"text": SAFE})):
        csp = res.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "script-src 'self'" in csp
        assert res.headers["x-content-type-options"] == "nosniff"
        assert res.headers["referrer-policy"] == "no-referrer"


def test_the_page_loads_nothing_from_other_sites() -> None:
    for name in ("index.html", "app.js", "style.css"):
        source = (STATIC / name).read_text(encoding="utf-8")
        loads = re.findall(r'(?:src|@import|url\()\s*=?\s*["\']?(https?:)', source)
        assert loads == [], name


def test_the_page_never_writes_text_as_html() -> None:
    """It displays arbitrary input, so markup must never be built from strings."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", script)


def test_findings_say_what_replaced_each_span(client: TestClient) -> None:
    body = client.post("/api/preview", json={"text": SAFE}).json()
    logs = next(d for d in body["destinations"] if d["destination"] == "logs")
    person = next(f for f in logs["findings"] if f["entity_type"] == "PERSON")
    assert person["replacement"] == Hasher(b"test-key").token("Maria Gonzalez", "PERSON")
    assert person["replacement"] in logs["text"]
    model = next(d for d in body["destinations"] if d["destination"] == "model")
    assert all(f["replacement"] is None for f in model["findings"])  # allowed, nothing replaced


def test_a_blocked_text_hands_over_no_replacements(client: TestClient) -> None:
    body = client.post("/api/preview", json={"text": f"{SAFE} My SSN is {SSN}."}).json()
    findings = [f for d in body["destinations"] for f in d["findings"]]
    assert {f["entity_type"] for f in findings} >= {"EMAIL_ADDRESS", "US_SSN"}
    assert all(f["replacement"] is None for f in findings)
