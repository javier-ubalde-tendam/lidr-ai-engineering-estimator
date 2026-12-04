"""HTTP contract of ``/v1/estimate/supervisor`` (Session 14).

Own Pydantic models on purpose: this layer must not import ``domain/graph`` (the state's
TypedDicts). Hours are engineer-hours. The classic contract (transcript -> estimate + status) is
kept; the only addition is one more ``status``: ``awaiting_human_review``.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.schemas.graph_estimation import BudgetMatchOut, ComponentOut

SupervisorStatus = Literal["validated", "needs_review", "awaiting_human_review", "rejected"]


class SupervisorEstimateRequest(BaseModel):
    transcript: str = Field(min_length=100, max_length=50_000)
    # Becomes the thread id (namespaced as ``s14:<estimation_id>``): reuse it to find the run again
    estimation_id: str | None = Field(default=None, min_length=1, max_length=128)


class ComponentHoursOverride(BaseModel):
    name: str = Field(min_length=1)
    hours: float = Field(ge=0)


class EstimateOverrides(BaseModel):
    """Corrected hours per component (only meaningful for ``decision="adjust"``)."""

    components: list[ComponentHoursOverride] = Field(default_factory=list)


class SupervisorResumeRequest(BaseModel):
    decision: Literal["approve", "adjust", "reject"]
    estimate_overrides: EstimateOverrides | None = None
    note: str | None = Field(default=None, max_length=1000)


class PendingReview(BaseModel):
    """What the human sees while the run is paused at the gate."""

    gate: str
    reasons: list[str] = Field(default_factory=list)
    confidence: float | None = None
    threshold: float | None = None
    proposed_estimate: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None


class RoutingRecordOut(BaseModel):
    step: int
    next_agent: str
    reason: str
    source: str


class AgentContributionOut(BaseModel):
    step: int
    agent: str
    action: str
    tool: str | None = None
    outcome: str
    summary: str = ""
    args_digest: str | None = None
    duration_ms: int | None = None


class SupervisorEstimateResponse(BaseModel):
    estimation_id: str
    status: SupervisorStatus
    # True while the run waits at the human gate
    paused: bool = False
    # None while paused: the proposal travels in ``pending_review.proposed_estimate``
    estimate: dict[str, Any] | None = None
    pending_review: PendingReview | None = None
    confidence: float | None = None
    requirements: list[str] = Field(default_factory=list)
    components: list[ComponentOut] = Field(default_factory=list)
    budget_matches: list[BudgetMatchOut] = Field(default_factory=list)
    routing_history: list[RoutingRecordOut] = Field(default_factory=list)
    agent_contributions: list[AgentContributionOut] = Field(default_factory=list)
    human_decision: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
