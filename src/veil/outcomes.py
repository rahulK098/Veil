"""Results Veil reports to callers outside Python: the MCP server and the hosted demo.

A ``ScrubOutcome`` is a ``ScrubResult`` made safe to hand over: a blocked result loses its
text (which is the original), and findings name the entity type, offsets and rule, never
the detected value. A finding's ``replacement`` is what already appears in the returned text
(``<PERSON>``, ``***-***-0142``, a hash token), so a caller can locate it there.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from veil.audit.schema import Outcome
from veil.middleware.guard import Guard
from veil.policy.engine import Decision, ScrubResult
from veil.policy.schema import Action, Destination

_STORAGE = frozenset({Destination.LOGS, Destination.VECTOR_STORE})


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
    replacement: str | None = Field(
        default=None,
        description="What replaced the span in the returned text (redact, mask or hash only)",
    )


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


def finding(decision: Decision, *, with_replacement: bool = True) -> Finding:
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
        replacement=decision.replacement if with_replacement else None,
    )


def to_outcome(result: ScrubResult, outcome: Outcome, operation_id: str | None) -> ScrubOutcome:
    return ScrubOutcome(
        destination=result.destination,
        outcome=outcome,
        blocked=result.blocked,
        # A blocked result carries the original text; it must never be handed over.
        text=None if result.blocked else result.text,
        # Nothing of a blocked text is handed over, not even a masked fragment of it.
        findings=[finding(d, with_replacement=not result.blocked) for d in result.decisions],
        operation_id=operation_id,
    )


def preview_destination(guard: Guard, text: str, destination: Destination) -> ScrubOutcome:
    """What one destination would do with ``text``. Not audited."""
    result = guard.scan(text, destination)
    if result.blocked:
        outcome = Outcome.DROPPED if destination in _STORAGE else Outcome.BLOCKED
    elif any(d.replacement is not None for d in result.applied_decisions):
        outcome = Outcome.SCRUBBED
    else:
        outcome = Outcome.PASSED
    return to_outcome(result, outcome, None)


def preview(guard: Guard, text: str) -> Preview:
    """What every destination would do with ``text``. Not audited."""
    return Preview(destinations=[preview_destination(guard, text, d) for d in Destination])
