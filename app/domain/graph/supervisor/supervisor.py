"""The hand-built supervisor: the node that decides WHO acts next (Session 14).

In Session 13 the order was written in ``build.py``. Here the model reads a short factual summary of
the state and picks the next specialist, and the graph obeys through ``Command(goto=...)``. It is
built by hand with ``StateGraph`` + ``Command`` (no ``create_supervisor``) because every decision
must be visible, overridable and logged. The model chooses; three deterministic brakes decide
whether the choice survives:

1. **Step budget** (``SUPERVISOR_MAX_STEPS``): cyclic return edges + an LLM router can ping-pong
   forever; the counter is the hard ceiling (``source="limit"``).
2. **Legality guard**: no agent whose inputs do not exist yet, and no agent that already acted.
   "Already acted" is read from ``routing_history``, NOT from whether its output is empty: a search
   that finds nothing leaves ``budget_matches`` empty and an output-based check would route back
   to it forever.
3. **Deterministic fallback**: the ladder extractor -> searcher -> generator -> validator ->
   finish, used when the LLM fails or proposes something illegal (``source="fallback"``). The graph
   finishes correctly even with the LLM down.
"""

from time import perf_counter
from typing import Any

import logfire
import structlog
from langgraph.types import Command

from app.domain.graph.nodes import GraphDependencies, _structured
from app.domain.graph.schemas import SupervisorDecision
from app.domain.graph.supervisor.privilege import args_digest, audit
from app.domain.graph.supervisor.state import AgentContribution, SupervisorState

log = structlog.get_logger()

AGENT_LADDER = [
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
]
FINISH = "finish"
GATE_NODE = "human_review_gate"

SYSTEM_PROMPT = (
    "You are the SUPERVISOR of a software-estimation multi-agent system. You do no estimation "
    "work yourself: you read a summary of the current state and choose which specialist acts "
    "next. Specialists and what each produces:\n"
    "- requirements_extractor: transcript -> `requirements` and `components`. Needs the "
    "transcript.\n"
    "- budget_searcher: searches the historical budgets and produces `budget_matches` (reference "
    "engineer-hours per component). Needs `components`.\n"
    "- estimate_generator: turns the references into an `estimate` in engineer-hours. Needs the "
    "search to have run.\n"
    "- coherence_validator: validates the estimate and produces `validation` and a confidence. "
    "Needs `estimate`.\n"
    "Rules: choose the ONE agent that can make progress now; never one whose inputs do not exist "
    "yet; never re-run an agent that already acted; choose 'finish' once the estimate has been "
    "produced AND validated. Explain your choice in one line."
)


def summarize_state(state: SupervisorState) -> str:
    """Short, factual digest for the router: counts and what exists, never the transcript."""
    components = state.get("components") or []
    matches = state.get("budget_matches") or []
    covered = len({match["component"] for match in matches})
    acted = [record.get("next_agent") for record in state.get("routing_history") or []]
    return "\n".join(
        [
            "Estimation state so far:",
            f"- transcript: {len(state.get('transcript') or '')} characters",
            f"- requirements: {len(state.get('requirements') or [])} extracted",
            f"- components: {len(components)} classified",
            f"- budget_matches: {len(matches)} refs, {covered}/{len(components)} components covered",
            f"- estimate: {'produced' if state.get('estimate') else 'not produced yet'}",
            f"- validation: {'done' if state.get('validation') else 'not done yet'}",
            f"- agents already dispatched: {', '.join(str(a) for a in acted) or 'none'}",
            "Which agent must act next?",
        ]
    )


def already_ran(agent: str, state: SupervisorState) -> bool:
    """Whether ``agent`` was already dispatched in this run (routing history, not outputs)."""
    return any(record.get("next_agent") == agent for record in state.get("routing_history") or [])


def inputs_ready(agent: str, state: SupervisorState) -> bool:
    """Whether the inputs of ``agent`` exist."""
    if agent == "requirements_extractor":
        return bool(state.get("transcript"))
    if agent == "budget_searcher":
        return bool(state.get("components"))
    if agent == "estimate_generator":
        # The search must have RUN, but may have found nothing: an estimate without precedent
        # still has to be produced (and flagged), otherwise the gate never sees that case
        return bool(state.get("components")) and already_ran("budget_searcher", state)
    if agent == "coherence_validator":
        return bool(state.get("estimate"))
    return False


def is_legal(target: str, state: SupervisorState) -> bool:
    """Whether routing to ``target`` is coherent with the state. Finishing is always legal."""
    if target == FINISH:
        return True
    if target not in AGENT_LADDER:
        return False
    return inputs_ready(target, state) and not already_ran(target, state)


def fallback_next(state: SupervisorState) -> str:
    """First agent of the ladder that is legal now, else ``finish``."""
    return next((agent for agent in AGENT_LADDER if is_legal(agent, state)), FINISH)


async def supervisor(state: SupervisorState, deps: GraphDependencies) -> Command[Any]:
    """Pick the next agent and return ``Command(goto=..., update=...)`` with the decision logged."""
    step = int(state.get("supervisor_steps") or 0)
    eid = state.get("estimation_id")
    max_steps = deps.settings.SUPERVISOR_MAX_STEPS
    row: AgentContribution

    with logfire.span("supervisor: route", estimation_id=eid, step=step) as span:
        if step >= max_steps:
            target, source = FINISH, "limit"
            reason = f"step budget of {max_steps} exhausted; finishing"
            row = audit(
                "supervisor",
                "route:limit",
                step=step,
                estimation_id=eid,
                tool=None,
                outcome="ok",
                digest=None,
                summary=reason,
            )
        else:
            summary = summarize_state(state)
            started = perf_counter()
            try:
                decision = await _structured(
                    deps,
                    system_prompt=SYSTEM_PROMPT,
                    user_message=summary,
                    response_model=SupervisorDecision,
                    model=deps.settings.SUPERVISOR_ROUTER_MODEL,
                    purpose="supervisor_route",
                )
                target, reason, source = decision.next_agent, decision.reason, "llm"
                outcome = "ok"
            except Exception as exc:  # noqa: BLE001 - routing must survive an LLM outage
                target, source, outcome = fallback_next(state), "fallback", "error"
                reason = f"router unavailable ({type(exc).__name__}); used the dependency ladder"
            if source == "llm" and not is_legal(target, state):
                proposed, target, source = target, fallback_next(state), "fallback"
                reason = f"router proposed '{proposed}', not legal in this state; used '{target}'"
            row = audit(
                "supervisor",
                "model:route",
                step=step,
                estimation_id=eid,
                tool=None,
                outcome=outcome,
                digest=args_digest(summary),
                summary=f"-> {target} ({source})",
                duration_ms=int((perf_counter() - started) * 1000),
            )

        goto = GATE_NODE if target == FINISH else target
        span.set_attribute("next_agent", target)
        span.set_attribute("source", source)
        log.info(
            "supervisor_route",
            estimation_id=eid,
            step=step,
            next_agent=target,
            source=source,
            reason=reason[:200],
        )
        return Command(
            goto=goto,
            update={
                "next_agent": target,
                "route_reason": reason,
                "supervisor_steps": step + 1,
                "routing_history": [
                    {"step": step, "next_agent": target, "reason": reason, "source": source}
                ],
                "agent_contributions": [row],
            },
        )
