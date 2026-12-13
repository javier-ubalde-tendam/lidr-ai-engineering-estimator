"""State of the supervisor graph (Session 14): the Session 13 state, extended.

``SupervisorState`` *inherits* ``EstimationState``, so the reducers of ``budget_matches`` and
``errors`` (``operator.add``) and the ``Component`` / ``BudgetMatch`` shapes come along unchanged.

Two new accumulators carry what this session is about:

- ``agent_contributions``: the audit trail. One row per action of an agent (model call, tool call,
  denied tool call, human decision).
- ``routing_history``: one row per supervisor decision, with its reason and its source.

Both use a **keyed (idempotent) reducer** instead of a bare ``operator.add``: ``interrupt()``
re-executes the interrupted node when the run resumes, so a plain concatenation would duplicate
every row written by that node. With a key, a re-emitted row *replaces* itself instead of
appending. The key of ``agent_contributions`` includes ``args_digest`` because one agent may call
one tool several times in a single step (the searcher calls ``search_budgets`` once per
component): without the digest the second call would overwrite the first one. This is a safety
net, not a licence: the gate still calls ``interrupt()`` before it writes anything.
"""

from collections.abc import Callable
from typing import Annotated, Any

# typing_extensions.TypedDict: Pydantic/LangGraph introspection requires it on Python < 3.12
from typing_extensions import TypedDict

from app.domain.graph.state import EstimationState


class AgentContribution(TypedDict, total=False):
    """One auditable action. ``outcome`` is ``ok`` | ``denied`` | ``error``.

    ``tool`` is ``None`` for model-only work and for the human decision, so the trail has no holes.
    ``args_digest`` is a short SHA-256 of the canonical arguments: it proves identity without
    storing the arguments (a transcript may carry personal data).
    """

    step: int
    agent: str
    action: str
    tool: str | None
    outcome: str
    summary: str
    args_digest: str | None
    duration_ms: int | None


class RoutingRecord(TypedDict, total=False):
    """One supervisor decision. ``source`` says who decided: ``llm`` | ``fallback`` | ``limit``."""

    step: int
    next_agent: str
    reason: str
    source: str


def _keyed_append(
    existing: list[dict[str, Any]] | None,
    new: list[dict[str, Any]] | None,
    *,
    key: Callable[[dict[str, Any]], tuple[Any, ...]],
) -> list[dict[str, Any]]:
    """Append-only, idempotent: first-seen order is kept, a repeated key replaces its row."""
    merged: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in [*(existing or []), *(new or [])]:
        merged[key(item)] = item
    return list(merged.values())


def contribution_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row.get("step"), row.get("agent"), row.get("action"), row.get("args_digest"))


def routing_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row.get("step"),)


def append_contributions(
    existing: list[AgentContribution] | None, new: list[AgentContribution] | None
) -> list[AgentContribution]:
    """Reducer of ``agent_contributions``, keyed by ``(step, agent, action, args_digest)``."""
    return _keyed_append(existing, new, key=contribution_key)  # type: ignore[return-value]


def append_routing(
    existing: list[RoutingRecord] | None, new: list[RoutingRecord] | None
) -> list[RoutingRecord]:
    """Reducer of ``routing_history``, keyed by ``step`` (one decision per step)."""
    return _keyed_append(existing, new, key=routing_key)  # type: ignore[return-value]


class SupervisorState(EstimationState, total=False):
    """State shared by the supervisor, the four agents and the human review gate."""

    # --- routing ---
    next_agent: str | None
    route_reason: str | None
    # No reducer on purpose: only the supervisor writes it (last write wins), so it is exact
    supervisor_steps: int
    routing_history: Annotated[list[RoutingRecord], append_routing]
    # --- audit trail ---
    agent_contributions: Annotated[list[AgentContribution], append_contributions]
    # --- facts written by coherence_validator (the gate owns the verdict) ---
    validation: dict[str, Any] | None
    confidence: float | None
    out_of_range: bool | None
    grounded_components: int | None
    # --- human_review_gate ---
    needs_human_review: bool | None
    review_reasons: list[str]
    human_decision: dict[str, Any] | None
