"""The MCP server, driven through a real MCP client connected in-process.

Uses the middleware's regex detector, so these run without spaCy. The stdio end-to-end test
at the bottom launches ``veil-mcp`` with the real engine and is marked ``slow``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters

from tests.middleware.conftest import FakeDetectionEngine
from veil.audit import MemoryAuditSink, Outcome, SQLiteAuditSink
from veil.audit.sink import AuditSink
from veil.mcp_server import MAX_TEXT_CHARS, create_server, main
from veil.middleware import Guard
from veil.policy import Hasher, load_policy

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "policies" / "default.yaml"
SSN = "536-22-8741"
SAFE = "Hi, I'm Maria Gonzalez (maria@example.com), can you help with my order?"
UNSAFE = f"Hi, I'm Maria Gonzalez. My SSN is {SSN}."

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _guard(sink: AuditSink) -> Guard:
    return Guard(
        load_policy(POLICY),
        detection=FakeDetectionEngine(),
        audit_sink=sink,
        hasher=Hasher(b"test-key"),
    )


@pytest.fixture
def sink() -> MemoryAuditSink:
    return MemoryAuditSink()


@pytest.fixture
def guard(sink: MemoryAuditSink) -> Guard:
    return _guard(sink)


async def _call(guard: Guard, tool: str, **arguments: Any) -> dict[str, Any]:
    async with Client(create_server(guard)) as client:
        result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def test_the_server_offers_three_tools_and_the_policy() -> None:
    async with Client(create_server(_guard(MemoryAuditSink()))) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        resources = [str(r.uri) for r in (await client.list_resources()).resources]
    assert set(tools) == {"scrub", "preview", "explain"}
    assert tools["preview"].annotations is not None
    assert tools["preview"].annotations.read_only_hint is True
    assert tools["scrub"].annotations is not None
    assert tools["scrub"].annotations.read_only_hint is False
    destination = tools["scrub"].input_schema["properties"]["destination"]
    assert set(destination["enum"]) == {"model", "response", "logs", "vector_store"}
    assert resources == ["veil://policy"]


async def test_scrub_passes_allowed_text_and_records_it(
    guard: Guard, sink: MemoryAuditSink
) -> None:
    out = await _call(guard, "scrub", text=SAFE, request_id="r1")
    assert out["text"] == SAFE
    assert out["blocked"] is False
    assert out["outcome"] == "passed"
    assert {f["entity_type"] for f in out["findings"]} == {"PERSON", "EMAIL_ADDRESS"}
    (operation,) = sink.operations
    assert operation.operation_id == out["operation_id"]
    assert operation.request_id == "r1"


async def test_scrub_hashes_names_for_logs(guard: Guard) -> None:
    out = await _call(guard, "scrub", text=SAFE, destination="logs")
    assert out["outcome"] == "scrubbed"
    assert Hasher(b"test-key").token("Maria Gonzalez", "PERSON") in out["text"]
    assert "Maria" not in out["text"]


async def test_a_block_is_a_result_without_the_text_and_never_echoes_the_value(
    guard: Guard, sink: MemoryAuditSink
) -> None:
    async with Client(create_server(guard)) as client:
        result = await client.call_tool("scrub", {"text": UNSAFE})
    assert not result.is_error  # refused by policy is an answer, not a tool failure
    out = result.structured_content
    assert out is not None
    assert out["blocked"] is True
    assert out["outcome"] == "blocked"
    assert out["text"] is None
    ssn = next(f for f in out["findings"] if f["entity_type"] == "US_SSN")
    assert ssn["rule"] == "entities.US_SSN" and ssn["action"] == "block"
    assert SSN not in result.model_dump_json()
    assert sink.operations[0].outcome == Outcome.BLOCKED


async def test_a_block_at_a_storage_destination_is_audited_as_dropped(
    guard: Guard, sink: MemoryAuditSink
) -> None:
    out = await _call(guard, "scrub", text=UNSAFE, destination="vector_store")
    assert out["blocked"] is True and out["text"] is None
    assert out["outcome"] == "dropped"
    assert sink.operations[0].outcome == Outcome.DROPPED


async def test_preview_covers_every_destination_and_records_nothing(
    guard: Guard, sink: MemoryAuditSink
) -> None:
    out = await _call(guard, "preview", text=SAFE)
    by_destination = {d["destination"]: d for d in out["destinations"]}
    assert set(by_destination) == {"model", "response", "logs", "vector_store"}
    assert by_destination["model"]["outcome"] == "passed"
    assert by_destination["response"]["text"] == (
        "Hi, I'm Maria Gonzalez (m****@example.com), can you help with my order?"
    )
    assert by_destination["logs"]["outcome"] == "scrubbed"
    assert all(d["operation_id"] is None for d in out["destinations"])
    assert sink.operations == []


async def test_preview_of_a_block_hides_the_text_everywhere(guard: Guard) -> None:
    out = await _call(guard, "preview", text=UNSAFE)
    assert all(d["blocked"] and d["text"] is None for d in out["destinations"])
    assert {d["outcome"] for d in out["destinations"]} == {"blocked", "dropped"}


@pytest.mark.parametrize("use_sqlite", [False, True], ids=["memory", "sqlite"])
async def test_explain_reads_back_the_rule_behind_each_finding(
    use_sqlite: bool, tmp_path: Path
) -> None:
    sink: AuditSink = SQLiteAuditSink(tmp_path / "audit.db") if use_sqlite else MemoryAuditSink()
    guard = _guard(sink)
    try:
        async with Client(create_server(guard)) as client:
            scrubbed = await client.call_tool("scrub", {"text": UNSAFE})
            assert scrubbed.structured_content is not None
            operation_id = scrubbed.structured_content["operation_id"]
            result = await client.call_tool("explain", {"operation_id": operation_id})
    finally:
        guard.close()
    out = result.structured_content
    assert out is not None
    assert out["found"] is True
    assert out["outcome"] == "blocked" and out["destination"] == "model"
    assert out["policy_name"] == "default"
    rules = {f["entity_type"]: f["action_rule"] for f in out["findings"]}
    assert rules["US_SSN"] == "entities.US_SSN"
    assert all("span_hash" not in f for f in out["findings"])


async def test_explain_an_unknown_operation(guard: Guard) -> None:
    out = await _call(guard, "explain", operation_id="no-such-operation")
    assert out["operation_id"] == "no-such-operation"
    assert out["found"] is False
    assert out["findings"] == []
    assert out.get("outcome") is None


async def test_text_over_the_limit_is_refused(guard: Guard, sink: MemoryAuditSink) -> None:
    async with Client(create_server(guard)) as client:
        result = await client.call_tool("scrub", {"text": "a" * (MAX_TEXT_CHARS + 1)})
    assert result.is_error
    assert "limit" in json.dumps(result.model_dump(mode="json"))
    assert sink.operations == []


async def test_an_unknown_destination_is_refused(guard: Guard) -> None:
    async with Client(create_server(guard)) as client:
        result = await client.call_tool("scrub", {"text": SAFE, "destination": "email"})
    assert result.is_error


async def test_the_policy_resource_is_the_active_policy(guard: Guard) -> None:
    async with Client(create_server(guard)) as client:
        resource = await client.read_resource("veil://policy")
    (content,) = resource.contents
    policy = json.loads(content.text)  # type: ignore[union-attr]
    assert policy["name"] == "default"
    assert policy["entities"]["US_SSN"]["action"] == "block"


def test_main_refuses_a_missing_policy(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--policy", str(tmp_path / "missing.yaml")])
    assert "policy file not found" in str(excinfo.value)


@pytest.mark.slow
async def test_veil_mcp_over_stdio_with_the_real_engine(tmp_path: Path) -> None:
    """The installed entry point, a real subprocess and spaCy: stdout carries only protocol."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "veil.mcp_server", "--policy", str(POLICY)],
        env={"VEIL_HASH_SECRET": "test-key", "VEIL_AUDIT_DB": str(tmp_path / "audit.db")},
        cwd=str(ROOT),
    )
    async with Client(params, read_timeout_seconds=120) as client:
        blocked = await client.call_tool("scrub", {"text": UNSAFE})
        logged = await client.call_tool("scrub", {"text": SAFE, "destination": "logs"})
    assert blocked.structured_content is not None and logged.structured_content is not None
    assert blocked.structured_content["blocked"] is True
    assert SSN not in blocked.model_dump_json()
    assert "Maria Gonzalez" not in logged.structured_content["text"]
    assert os.path.getsize(tmp_path / "audit.db") > 0
