"""Veil as an MCP server: any agent can call the scrubber as a tool (ADR-0015).

Three tools and one resource, all backed by one ``Guard``:

* ``scrub(text, destination)`` scrubs text for one destination and writes the audit log, as
  ``inbound``/``outbound``/``for_storage`` do. A block is returned to the agent as a result
  with ``text: null``, not raised as an error, so the agent can tell "refused by policy" apart
  from "the tool broke".
* ``preview(text)`` shows what every destination would do, without auditing. A dry run.
* ``explain(operation_id)`` reads one audited operation back: which rule decided each finding.
* ``veil://policy`` is the active policy.

Nothing here returns a raw sensitive value. Findings carry the entity type, offsets into the
caller's own text and the rule that fired, never the span itself. Expected refusals raise
``ToolError``, whose message reaches the agent; any other exception is reported by the SDK as a
bare "Error executing tool", so an exception that quotes the input never leaves the server.

Run it with ``veil-mcp`` (stdio, for a local agent) or ``veil-mcp --transport streamable-http``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as exc:  # pragma: no cover - depends on the install
    raise ImportError("veil's MCP server needs the 'mcp' extra: pip install 'veil[mcp]'") from exc

from veil import __version__
from veil.audit.schema import DetectionRecord, OperationRecord, Outcome
from veil.audit.sink import AuditSink, MemoryAuditSink, SQLiteAuditSink
from veil.middleware.guard import Guard
from veil.policy.engine import Decision, ScrubResult
from veil.policy.schema import Action, Destination

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 100_000
"""Longest text one call accepts. Detection is roughly linear in length; this bounds a call."""

INSTRUCTIONS = """\
Veil scrubs personal data and secrets from text according to a policy.
Call `scrub` before sending text to a model, returning it to a user, or writing it to logs or a
vector store, and use the text it returns instead of the original. If `blocked` is true, do not
send the original anywhere: tell the user what kind of data was refused (the `findings` say).
Call `preview` to see what each destination would do without recording anything, and `explain`
with an `operation_id` to see which policy rule decided each finding."""

DestinationName = Literal["model", "response", "logs", "vector_store"]


class Finding(BaseModel):
    """One detection and what policy did with it. Never carries the detected value."""

    entity_type: str
    start: int = Field(description="Offset of the span in the text you sent")
    end: int
    confidence: float
    action: Action
    applied: bool = Field(description="False when confidence was below the rule's threshold")
    rule: str = Field(description="Policy path that chose the action, e.g. entities.US_SSN")
    reason: str | None = None


class ScrubOutcome(BaseModel):
    destination: Destination
    outcome: Outcome
    blocked: bool
    text: str | None = Field(
        description="The scrubbed text to use instead of the original; null when blocked"
    )
    findings: list[Finding]
    operation_id: str | None = Field(
        default=None, description="Audit operation to pass to `explain`; null for a preview"
    )


class Preview(BaseModel):
    destinations: list[ScrubOutcome]


class AuditedFinding(BaseModel):
    entity_type: str
    start: int
    end: int
    confidence: float
    threshold: float
    action: Action
    applied: bool
    action_rule: str
    threshold_rule: str
    reason: str | None = None


class Explanation(BaseModel):
    operation_id: str
    found: bool
    destination: Destination | None = None
    outcome: Outcome | None = None
    policy_name: str | None = None
    timestamp: datetime | None = None
    findings: list[AuditedFinding] = Field(default_factory=list)


def create_server(guard: Guard) -> MCPServer:
    """Build the MCP server around an existing ``Guard``."""
    server = MCPServer(name="veil", version=__version__, instructions=INSTRUCTIONS)

    @server.tool(
        title="Scrub text for a destination",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False),
    )
    def scrub(
        text: str, destination: DestinationName = "model", request_id: str | None = None
    ) -> ScrubOutcome:
        """Scrub text for one destination under the active policy and record it in the audit log.

        Use the returned `text` instead of the original. When `blocked` is true the text must
        not be sent: `findings` name what was refused and the rule that refused it.
        """
        _check_length(text)
        result, operation = guard.check(text, Destination(destination), request_id=request_id)
        return _outcome(result, operation.outcome, operation.operation_id)

    @server.tool(
        title="Preview every destination",
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
    )
    def preview(text: str) -> Preview:
        """Show what each destination would do with this text. Nothing is recorded."""
        _check_length(text)
        return Preview(destinations=[_preview(guard, text, dest) for dest in Destination])

    @server.tool(
        title="Explain an audited operation",
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True),
    )
    def explain(operation_id: str) -> Explanation:
        """Read back one audited `scrub` call: the outcome and the rule behind each finding."""
        return _explain(guard.audit.sink, operation_id)

    @server.resource(
        "veil://policy",
        title="Active policy",
        description="The policy every tool applies",
        mime_type="application/json",
    )
    def policy() -> str:
        return guard.policy.model_dump_json(indent=2)

    return server


def _check_length(text: str) -> None:
    if len(text) > MAX_TEXT_CHARS:
        raise ToolError(f"text is {len(text):,} characters; the limit is {MAX_TEXT_CHARS:,}")


def _finding(decision: Decision) -> Finding:
    det = decision.detection
    return Finding(
        entity_type=det.entity_type,
        start=det.start,
        end=det.end,
        confidence=round(det.confidence, 3),
        action=decision.action,
        applied=decision.applied,
        rule=decision.rule.action_rule,
        reason=decision.rule.reason,
    )


def _outcome(result: ScrubResult, outcome: Outcome, operation_id: str | None) -> ScrubOutcome:
    return ScrubOutcome(
        destination=result.destination,
        outcome=outcome,
        blocked=result.blocked,
        # A blocked result carries the original text; it must never leave the server.
        text=None if result.blocked else result.text,
        findings=[_finding(d) for d in result.decisions],
        operation_id=operation_id,
    )


def _preview(guard: Guard, text: str, destination: Destination) -> ScrubOutcome:
    result = guard.scan(text, destination)
    if result.blocked:
        storage = destination in (Destination.LOGS, Destination.VECTOR_STORE)
        outcome = Outcome.DROPPED if storage else Outcome.BLOCKED
    elif any(d.replacement is not None for d in result.applied_decisions):
        outcome = Outcome.SCRUBBED
    else:
        outcome = Outcome.PASSED
    return _outcome(result, outcome, None)


def _explain(sink: AuditSink, operation_id: str) -> Explanation:
    operation, detections = _lookup(sink, operation_id)
    if operation is None:
        return Explanation(operation_id=operation_id, found=False)
    return Explanation(
        operation_id=operation_id,
        found=True,
        destination=operation.destination,
        outcome=operation.outcome,
        policy_name=operation.policy_name,
        timestamp=operation.timestamp,
        findings=[
            AuditedFinding.model_validate(d.model_dump(exclude={"span_hash"})) for d in detections
        ],
    )


def _lookup(
    sink: AuditSink, operation_id: str
) -> tuple[OperationRecord | None, Sequence[DetectionRecord]]:
    if isinstance(sink, SQLiteAuditSink):
        return sink.operation(operation_id), sink.detections_for_operation(operation_id)
    if isinstance(sink, MemoryAuditSink):
        operation = next((o for o in sink.operations if o.operation_id == operation_id), None)
        found = [d for d in sink.detections if d.operation_id == operation_id]
        return operation, sorted(found, key=lambda d: (d.start, d.end))
    raise ToolError(f"explain needs a SQLite or memory audit sink, not {type(sink).__name__}")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="veil-mcp", description="Run Veil as an MCP server.")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path(os.environ.get("VEIL_POLICY", "policies/default.yaml")),
        help="policy YAML (env VEIL_POLICY; default policies/default.yaml)",
    )
    parser.add_argument(
        "--audit-db",
        type=Path,
        default=os.environ.get("VEIL_AUDIT_DB"),
        help="SQLite audit log (env VEIL_AUDIT_DB; default: in memory, lost on exit)",
    )
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    # stdout carries the MCP protocol under stdio, so every log line goes to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    if not args.policy.is_file():
        sys.exit(f"veil-mcp: policy file not found: {args.policy} (set --policy or VEIL_POLICY)")
    guard = Guard.from_policy(args.policy, audit_db=args.audit_db)
    logger.info("loading the detection model")
    guard.warm_up()
    server = create_server(guard)
    try:
        if args.transport == "stdio":
            server.run("stdio")
        else:
            server.run("streamable-http", host=args.host, port=args.port)
    finally:
        guard.close()


if __name__ == "__main__":  # pragma: no cover
    main()
