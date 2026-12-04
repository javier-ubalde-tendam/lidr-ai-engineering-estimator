"""``/v1/estimate/supervisor``: the Session 14 multi-agent flow with human review.

Three verbs over one thread, in the style of ``estimate_graph.py``:

- ``POST /v1/estimate/supervisor``: START. Runs to the end or until the review gate pauses; a
  paused run answers 200 with ``status="awaiting_human_review"`` and ``pending_review``.
- ``POST /v1/estimate/supervisor/{estimation_id}/resume``: RESUME with the human decision.
  404 if the thread does not exist, 409 if nothing is pending (so a second resume is safe).
- ``GET /v1/estimate/supervisor/{estimation_id}/state``: snapshot of the checkpoint, to recover a
  pause later.

``app.state.supervisor_graph is None`` -> 503; a graph that raises -> 502. The thread id is
namespaced as ``s14:<estimation_id>`` because both graphs share one checkpoints table.
"""

from typing import Any
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from langgraph.types import Command

from app.api.rate_limiting import limiter
from app.api.security import require_estimate_key
from app.domain.schemas.supervisor_estimation import (
    PendingReview,
    SupervisorEstimateRequest,
    SupervisorEstimateResponse,
    SupervisorResumeRequest,
)

log = structlog.get_logger()

router = APIRouter(prefix="/v1/estimate", tags=["estimate-supervisor"])

THREAD_PREFIX = "s14"


def thread_config(estimation_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": f"{THREAD_PREFIX}:{estimation_id}"}}


def _graph(request: Request) -> Any:
    graph = getattr(request.app.state, "supervisor_graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="The supervisor graph is not available.")
    return graph


def _pending_review(snapshot: Any) -> PendingReview | None:
    """The interrupt payload when the run is paused at the gate, else None."""
    if not snapshot.next:
        return None
    interrupts = snapshot.interrupts or [i for task in snapshot.tasks for i in task.interrupts]
    payload: dict[str, Any] = interrupts[0].value if interrupts else {}
    return PendingReview(
        gate=payload.get("gate", "human_review"),
        reasons=payload.get("reasons", []),
        confidence=payload.get("confidence"),
        threshold=payload.get("threshold"),
        proposed_estimate=payload.get("estimate"),
        validation=payload.get("validation"),
    )


def _response(estimation_id: str, snapshot: Any) -> SupervisorEstimateResponse:
    values: dict[str, Any] = snapshot.values or {}
    pending = _pending_review(snapshot)
    # "awaiting_human_review" is derived, never stored: the gate writes nothing before interrupt()
    status = "awaiting_human_review" if pending else (values.get("status") or "needs_review")
    return SupervisorEstimateResponse(
        estimation_id=estimation_id,
        status=status,
        paused=pending is not None,
        estimate=None if pending else values.get("estimate"),
        pending_review=pending,
        confidence=values.get("confidence"),
        requirements=values.get("requirements", []),
        components=values.get("components", []),
        budget_matches=values.get("budget_matches", []),
        routing_history=values.get("routing_history", []),
        agent_contributions=values.get("agent_contributions", []),
        human_decision=values.get("human_decision"),
        errors=values.get("errors", []),
    )


@router.post(
    "/supervisor",
    response_model=SupervisorEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("5/minute")
async def estimate_supervisor(
    request: Request,  # slowapi needs the Starlette request under this exact name
    payload: SupervisorEstimateRequest,
) -> SupervisorEstimateResponse:
    """Start a supervisor run: it ends with an estimate or pauses for human review."""
    graph = _graph(request)
    estimation_id = payload.estimation_id or str(uuid4())
    config = thread_config(estimation_id)
    try:
        await graph.ainvoke(
            {"transcript": payload.transcript, "estimation_id": estimation_id}, config
        )
        snapshot = await graph.aget_state(config)
    except Exception as exc:
        log.error("supervisor_failed", estimation_id=estimation_id, error_type=type(exc).__name__)
        raise HTTPException(status_code=502, detail="The supervisor graph failed.") from exc
    return _response(estimation_id, snapshot)


@router.post(
    "/supervisor/{estimation_id}/resume",
    response_model=SupervisorEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("10/minute")
async def resume_supervisor(
    request: Request,
    estimation_id: str,
    payload: SupervisorResumeRequest,
) -> SupervisorEstimateResponse:
    """Resume a paused run with the human decision and return the final result."""
    graph = _graph(request)
    config = thread_config(estimation_id)
    try:
        snapshot = await graph.aget_state(config)
        if not snapshot.created_at and not snapshot.values:
            raise HTTPException(status_code=404, detail="Unknown estimation_id.")
        if not snapshot.next:
            raise HTTPException(status_code=409, detail="Nothing is pending for this estimation.")
        await graph.ainvoke(Command(resume=payload.model_dump(exclude_none=True)), config)
        snapshot = await graph.aget_state(config)
    except HTTPException:
        raise
    except Exception as exc:
        log.error(
            "supervisor_resume_failed", estimation_id=estimation_id, error_type=type(exc).__name__
        )
        raise HTTPException(status_code=502, detail="The supervisor graph failed.") from exc
    return _response(estimation_id, snapshot)


@router.get(
    "/supervisor/{estimation_id}/state",
    response_model=SupervisorEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("60/minute")
async def supervisor_state(request: Request, estimation_id: str) -> SupervisorEstimateResponse:
    """Snapshot of the persisted run (pending review included)."""
    graph = _graph(request)
    try:
        snapshot = await graph.aget_state(thread_config(estimation_id))
    except Exception as exc:
        log.error(
            "supervisor_state_failed", estimation_id=estimation_id, error_type=type(exc).__name__
        )
        raise HTTPException(status_code=502, detail="The supervisor graph failed.") from exc
    if not snapshot.created_at and not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown estimation_id.")
    return _response(estimation_id, snapshot)
