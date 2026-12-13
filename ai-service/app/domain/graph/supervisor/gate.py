"""Human-in-the-loop gate (Session 14, Level 2): pause on a SIGNAL, not unconditionally.

``coherence_validator`` writes FACTS (``confidence``, ``out_of_range``, ``grounded_components``);
this module owns the VERDICT. That split lets the thresholds move through configuration without
touching the validator. The gate pauses when ANY of these holds:

1. the deterministic confidence is below ``SUPERVISOR_CONFIDENCE_THRESHOLD``,
2. a component falls outside the range its historical references imply,
3. the transcript has no precedent: ``grounded / total < SUPERVISOR_MIN_GROUNDED_RATIO``.
"""

from typing import Any

import logfire
import structlog
from langgraph.types import interrupt

from app.config import Settings
from app.domain.graph.nodes import STATUS_VALIDATED, GraphDependencies
from app.domain.graph.supervisor.privilege import audit
from app.domain.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

STATUS_REJECTED = "rejected"
DECISIONS = ("approve", "adjust", "reject")
GATE_NAME = "human_review"


def review_reasons(state: SupervisorState, settings: Settings) -> list[str]:
    """Trigger conditions that currently hold; an empty list means "ship it".

    A PURE function of the state (no I/O, no clock, no randomness). That is a correctness
    requirement: ``interrupt()`` re-executes the node on resume, so the pause / no-pause branch
    must be taken the same way the second time.
    """
    reasons: list[str] = []

    confidence = state.get("confidence")
    if confidence is not None and confidence < settings.SUPERVISOR_CONFIDENCE_THRESHOLD:
        reasons.append(
            f"confidence {confidence:.2f} is below the "
            f"{settings.SUPERVISOR_CONFIDENCE_THRESHOLD:.2f} threshold"
        )

    if state.get("out_of_range"):
        reasons.append(
            "at least one component is outside the range implied by its historical references"
        )

    total = len(state.get("components") or [])
    grounded = state.get("grounded_components") or 0
    if total and grounded / total < settings.SUPERVISOR_MIN_GROUNDED_RATIO:
        reasons.append(f"only {grounded}/{total} components have a precedent in the history")

    return reasons


def _override_hours(overrides: dict[str, Any]) -> dict[str, float]:
    """``estimate_overrides`` -> {component name: hours}. Invalid or negative rows are ignored."""
    hours: dict[str, float] = {}
    for item in overrides.get("components") or []:
        try:
            value = float(item["hours"])
            name = str(item["name"])
        except (KeyError, TypeError, ValueError):
            continue
        if value >= 0:
            hours[name] = value
    return hours


def apply_decision(estimate: dict[str, Any] | None, decision: dict[str, Any]) -> tuple[Any, str]:
    """Fold the human decision into the estimate. Returns ``(estimate, status)``."""
    action = decision.get("decision")
    if action not in DECISIONS:
        raise ValueError(f"unknown review decision: {action!r}")
    if action == "reject":
        # Kept as is: a rejected proposal is evidence, overwriting it would destroy it
        return estimate, STATUS_REJECTED
    if action == "adjust" and estimate:
        corrected = _override_hours(decision.get("estimate_overrides") or {})
        components = [
            {**component, "hours": corrected.get(component["name"], component["hours"])}
            for component in estimate["components"]
        ]
        # The merge is per component, so the headline total must be derived again
        estimate = {
            **estimate,
            "components": components,
            "total_hours": round(sum(component["hours"] for component in components), 1),
        }
    return estimate, STATUS_VALIDATED


async def human_review_gate(state: SupervisorState, deps: GraphDependencies) -> dict[str, Any]:
    """Pause for a person when a trigger holds; otherwise fall through.

    ``interrupt()`` is the FIRST effectful call: nothing is written to the state or the log above
    it, because a resume re-executes this node from the top. Resume payload::

        {"decision": "approve" | "adjust" | "reject",
         "estimate_overrides": {"components": [{"name": ..., "hours": ...}]},  # "adjust" only
         "note": "..."}
    """
    reasons = review_reasons(state, deps.settings)  # pure read: safe above the interrupt

    if not reasons:
        with logfire.span("gate: human_review_gate", paused=False):
            log.info("human_review_skipped", estimation_id=state.get("estimation_id"))
            return {"needs_human_review": False, "review_reasons": []}

    answer = interrupt(
        {
            "gate": GATE_NAME,
            "estimation_id": state.get("estimation_id"),
            "reasons": reasons,
            "confidence": state.get("confidence"),
            "threshold": deps.settings.SUPERVISOR_CONFIDENCE_THRESHOLD,
            "estimate": state.get("estimate"),
            "validation": state.get("validation"),
            "routing_history": state.get("routing_history") or [],
        }
    )

    with logfire.span("gate: human_review_gate", paused=True) as span:
        decision: dict[str, Any] = answer or {}
        estimate, status = apply_decision(state.get("estimate"), decision)
        span.set_attribute("decision", decision.get("decision"))
        row = audit(
            "human",
            "review_decision",
            step=max(int(state.get("supervisor_steps") or 1) - 1, 0),
            estimation_id=state.get("estimation_id"),
            tool=None,
            outcome="ok",
            digest=None,
            summary=f"human {decision.get('decision')}: {decision.get('note') or '-'}",
        )
        return {
            "estimate": estimate,
            "status": status,
            "human_decision": decision,
            "needs_human_review": True,
            "review_reasons": reasons,
            "agent_contributions": [row],
        }
