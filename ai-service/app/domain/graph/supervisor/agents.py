"""The four specialist agents of the supervisor graph (Session 14).

Each agent is a pure ``async def agent(state, deps) -> dict``: it reads the state, returns a
*partial update* and never mutates its input. Every body runs inside a Logfire span
``agent: <name>`` and adds its audit rows to ``agent_contributions``. Tools are only reachable
through ``guarded_dispatch``, which enforces ``AGENT_PRIVILEGES``; ``requirements_extractor``
never touches the tool registry (it only talks to the model).

The ``step`` of an agent is the step of the supervisor decision that dispatched it, so the audit
trail and ``routing_history`` line up.
"""

from time import perf_counter
from typing import Any

import logfire

from app.domain.graph.nodes import (
    CLASSIFY_SYSTEM_PROMPT,
    EXTRACT_SYSTEM_PROMPT,
    STATUS_NEEDS_REVIEW,
    STATUS_VALIDATED,
    GraphDependencies,
    _component_query,
    _structured,
    _validation_args,
)
from app.domain.graph.schemas import ComponentClassification, RequirementsExtraction
from app.domain.graph.state import BudgetMatch, Component
from app.domain.graph.supervisor.privilege import args_digest, audit, guarded_dispatch
from app.domain.graph.supervisor.state import AgentContribution, SupervisorState
from app.generation.agentic.agent_schemas import AgentEstimate
from app.generation.agentic.agent_tools import CONTINGENCY_FACTOR, build_tool_registry

# Confidence = grounded fraction of the components minus this penalty per validation issue
ISSUE_PENALTY = 0.15


def agent_step(state: SupervisorState) -> int:
    """Step of the supervisor decision that dispatched the running agent."""
    return max(int(state.get("supervisor_steps") or 1) - 1, 0)


def _ms(started: float) -> int:
    return int((perf_counter() - started) * 1000)


async def requirements_extractor(state: SupervisorState, deps: GraphDependencies) -> dict[str, Any]:
    """Transcript -> requirements -> components. Two structured model calls, no tools."""
    agent, step, eid = "requirements_extractor", agent_step(state), state.get("estimation_id")
    with logfire.span(f"agent: {agent}", estimation_id=eid, step=step):
        started = perf_counter()
        extraction = await _structured(
            deps,
            system_prompt=EXTRACT_SYSTEM_PROMPT,
            user_message=state["transcript"],
            response_model=RequirementsExtraction,
            model=deps.settings.GRAPH_EXTRACTION_MODEL,
            purpose="supervisor_extract_requirements",
        )
        requirements = extraction.requirements
        rows = [
            audit(
                agent,
                "model:extract_requirements",
                step=step,
                estimation_id=eid,
                tool=None,
                outcome="ok",
                digest=args_digest(state["transcript"]),
                summary=f"{len(requirements)} requirements extracted",
                duration_ms=_ms(started),
            )
        ]
        if not requirements:
            return {
                "requirements": [],
                "components": [],
                "errors": ["requirements_extractor: no requirements found in the transcript"],
                "agent_contributions": rows,
            }

        started = perf_counter()
        classification = await _structured(
            deps,
            system_prompt=CLASSIFY_SYSTEM_PROMPT,
            user_message="\n".join(f"- {requirement}" for requirement in requirements),
            response_model=ComponentClassification,
            model=deps.settings.GRAPH_EXTRACTION_MODEL,
            purpose="supervisor_classify_components",
        )
        components: list[Component] = [
            {"name": item.name, "category": item.category} for item in classification.components
        ]
        rows.append(
            audit(
                agent,
                "model:classify_components",
                step=step,
                estimation_id=eid,
                tool=None,
                outcome="ok",
                digest=args_digest(requirements),
                summary=f"{len(components)} components classified",
                duration_ms=_ms(started),
            )
        )
        return {
            "requirements": requirements,
            "components": components,
            "agent_contributions": rows,
        }


async def budget_searcher(state: SupervisorState, deps: GraphDependencies) -> dict[str, Any]:
    """One ``search_budgets`` call per component; a failing component is a soft error."""
    agent, step, eid = "budget_searcher", agent_step(state), state.get("estimation_id")
    with logfire.span(f"agent: {agent}", estimation_id=eid, step=step):
        registry = build_tool_registry(deps.search_backend)
        matches: list[BudgetMatch] = []
        errors: list[str] = []
        rows: list[AgentContribution] = []
        for component in state.get("components", []):
            result, row = await guarded_dispatch(
                agent,
                "search_budgets",
                {"query": _component_query(component)},
                step=step,
                estimation_id=eid,
                registry=registry,
            )
            rows.append(row)
            if row["outcome"] != "ok":
                errors.append(
                    f"search_budgets failed for '{component['name']}': {row['summary'][:200]}"
                )
                continue
            for item in result.get("items", []):
                if item.get("estimated_hours") is None:
                    continue
                matches.append(
                    {
                        "component": component["name"],
                        "reference_budget_id": item.get("budget_id"),
                        "amount": float(item["estimated_hours"]),
                        "distance": float(item.get("distance", 1.0)),
                    }
                )
        # Only what is new: the reducer of budget_matches concatenates it
        return {"budget_matches": matches, "errors": errors, "agent_contributions": rows}


def _calculation_args(state: SupervisorState) -> dict[str, Any]:
    """``calculate_estimate`` arguments: one task per component with its references."""
    matches = state.get("budget_matches", [])
    components = []
    for component in state.get("components", []):
        references = [
            {
                "budget_id": match["reference_budget_id"] or "unknown",
                "estimated_hours": match["amount"],
            }
            for match in matches
            if match["component"] == component["name"]
        ]
        components.append(
            {
                "name": component["name"],
                "tasks": [{"name": component["name"], "references": references}],
            }
        )
    return {"components": components}


def _estimate_from_calculation(calculation: dict[str, Any]) -> dict[str, Any]:
    """Same shape as the Session 13 estimate (``AgentEstimate``): hours per component + notes."""
    components = [
        {
            "name": item["name"],
            "hours": item["estimated_hours"],
            "reference_budget_ids": item["reference_budget_ids"],
        }
        for item in calculation["components"]
    ]
    unbudgeted = [item["name"] for item in calculation["components"] if item["unbudgeted_tasks"]]
    notes = (
        "Engineer-hours: median of the historical hours of each component plus a "
        f"{CONTINGENCY_FACTOR:.0%} contingency (calculate_estimate)."
    )
    if unbudgeted:
        notes += (
            f" No historical reference for: {', '.join(unbudgeted)}. They count as 0 h, so the "
            "total is a lower bound."
        )
    estimate = AgentEstimate.model_validate(
        {
            "components": components,
            "total_hours": round(sum(component["hours"] for component in components), 1),
            "notes": notes,
        }
    )
    return estimate.model_dump()


async def estimate_generator(state: SupervisorState, deps: GraphDependencies) -> dict[str, Any]:
    """Turn the references into an estimate with ``calculate_estimate`` (deterministic, no LLM)."""
    agent, step, eid = "estimate_generator", agent_step(state), state.get("estimation_id")
    with logfire.span(f"agent: {agent}", estimation_id=eid, step=step):
        if not state.get("components"):
            return {"estimate": None, "errors": ["estimate_generator: no components to estimate"]}
        result, row = await guarded_dispatch(
            agent,
            "calculate_estimate",
            _calculation_args(state),
            step=step,
            estimation_id=eid,
            registry=build_tool_registry(deps.search_backend),
        )
        if row["outcome"] != "ok":
            return {
                "estimate": None,
                "errors": [f"calculate_estimate failed: {row['summary'][:200]}"],
                "agent_contributions": [row],
            }
        return {"estimate": _estimate_from_calculation(result), "agent_contributions": [row]}


def _is_out_of_range(state: SupervisorState, estimate: dict[str, Any], factor: float) -> bool:
    """Any component with references whose hours leave [min(refs) / factor, max(refs) * factor]."""
    matches = state.get("budget_matches", [])
    for component in estimate["components"]:
        refs = [m["amount"] for m in matches if m["component"] == component["name"]]
        if refs and not min(refs) / factor <= component["hours"] <= max(refs) * factor:
            return True
    return False


async def coherence_validator(state: SupervisorState, deps: GraphDependencies) -> dict[str, Any]:
    """Run ``validate_estimate`` and write FACTS (confidence, range, grounding), not verdicts.

    The confidence is deterministic: grounded fraction of the components minus a penalty per
    issue. A self-reported LLM confidence is never trusted.
    """
    agent, step, eid = "coherence_validator", agent_step(state), state.get("estimation_id")
    with logfire.span(f"agent: {agent}", estimation_id=eid, step=step) as span:
        estimate = state.get("estimate")
        if not estimate:
            row = audit(
                agent,
                "skip:no_estimate",
                step=step,
                estimation_id=eid,
                tool=None,
                outcome="error",
                digest=None,
                summary="no estimate to validate",
            )
            return {
                "status": STATUS_NEEDS_REVIEW,
                "errors": ["no_estimate: nothing to validate"],
                "agent_contributions": [row],
            }
        report, row = await guarded_dispatch(
            agent,
            "validate_estimate",
            _validation_args(state, estimate),
            step=step,
            estimation_id=eid,
            registry=build_tool_registry(deps.search_backend),
        )
        if row["outcome"] != "ok":
            return {
                "status": STATUS_NEEDS_REVIEW,
                "errors": [f"validate_estimate failed: {row['summary'][:200]}"],
                "agent_contributions": [row],
            }

        components = state.get("components", [])
        matched = {match["component"] for match in state.get("budget_matches", [])}
        grounded = sum(1 for component in components if component["name"] in matched)
        ratio = grounded / len(components) if components else 0.0
        confidence = round(max(0.0, min(1.0, ratio - ISSUE_PENALTY * len(report["issues"]))), 3)
        factor = deps.settings.SUPERVISOR_OUT_OF_RANGE_FACTOR
        out_of_range = _is_out_of_range(state, estimate, factor)
        status = STATUS_VALIDATED if report["ok"] else STATUS_NEEDS_REVIEW
        span.set_attribute("status", status)
        span.set_attribute("confidence", confidence)
        issues = [
            f"[{issue['code']}] {issue['where'] or 'estimate'}: {issue['message']}"
            for issue in report["issues"]
        ]
        return {
            "validation": report,
            "confidence": confidence,
            "out_of_range": out_of_range,
            "grounded_components": grounded,
            "status": status,
            "errors": issues,
            "agent_contributions": [row],
        }
