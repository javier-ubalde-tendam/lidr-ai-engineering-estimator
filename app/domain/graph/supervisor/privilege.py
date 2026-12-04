"""Least privilege that is *enforced*, plus the audit trail (Session 14, Levels 1 and 3).

"Each agent only uses its own tools" is a sentence until something checks it. This module is the
check: a declarative allowlist per agent and ``guarded_dispatch``, which consults the table
**before** executing anything and records every attempt, allowed or denied.

Every action (model call, tool call, denial, human decision) emits one ``agent_action`` structlog
event with always the same keys, so a run can be rebuilt from the log by filtering on
``estimation_id``. A denial additionally emits ``agent_privilege_denied`` at error level.
"""

import hashlib
import json
from time import perf_counter
from typing import Any

import structlog

from app.domain.graph.supervisor.state import AgentContribution
from app.generation.agentic.agent_tools import ToolRegistry

log = structlog.get_logger()

SUMMARY_MAX_CHARS = 200

AGENT_PRIVILEGES: dict[str, frozenset[str]] = {
    # Routes only: with no tools it stays a router and not a fifth worker
    "supervisor": frozenset(),
    # Model only: its empty row is the point, not an omission
    "requirements_extractor": frozenset(),
    "budget_searcher": frozenset({"search_budgets"}),
    "estimate_generator": frozenset({"calculate_estimate"}),
    "coherence_validator": frozenset({"validate_estimate"}),
}


class PrivilegeViolation(RuntimeError):
    """An agent tried to use a tool outside its allowlist."""

    def __init__(self, agent: str, tool: str, allowed: frozenset[str]) -> None:
        self.agent = agent
        self.tool = tool
        self.allowed = allowed
        super().__init__(
            f"agent '{agent}' tried tool '{tool}'; its allowlist is {sorted(allowed) or 'empty'}"
        )


def allowed_tools(agent: str) -> frozenset[str]:
    """Allowlist of ``agent``; an unknown agent has no privileges at all."""
    return AGENT_PRIVILEGES.get(agent, frozenset())


def args_digest(payload: Any) -> str:
    """Short SHA-256 of the canonical JSON of ``payload`` (identity without storing the content)."""
    canonical = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def audit(
    agent: str,
    action: str,
    *,
    step: int,
    estimation_id: str | None,
    tool: str | None,
    outcome: str,
    digest: str | None,
    summary: str,
    duration_ms: int | None = None,
) -> AgentContribution:
    """Emit the ``agent_action`` event (fixed keys) and return the matching audit row."""
    summary = summary[:SUMMARY_MAX_CHARS]
    log.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent=agent,
        action=action,
        tool=tool,
        outcome=outcome,
        args_digest=digest,
        result_summary=summary,
        duration_ms=duration_ms,
    )
    return {
        "step": step,
        "agent": agent,
        "action": action,
        "tool": tool,
        "outcome": outcome,
        "summary": summary,
        "args_digest": digest,
        "duration_ms": duration_ms,
    }


async def guarded_dispatch(
    agent: str,
    tool: str,
    args: dict[str, Any],
    *,
    step: int,
    estimation_id: str | None,
    registry: ToolRegistry,
) -> tuple[dict[str, Any], AgentContribution]:
    """Check the allowlist, run the tool, time it and return ``(result, audit row)``.

    A denied tool is **never executed**: the result is ``{"ok": False, "error":
    "privilege_denied", ...}`` and the row has ``outcome="denied"``, so the run goes on and the
    violation stays visible in the trail. A tool that raises becomes ``outcome="error"``; the
    graph is never taken down by a bad tool call.
    """
    started = perf_counter()
    digest = args_digest(args)
    action = f"tool:{tool}"
    allowed = allowed_tools(agent)

    if tool not in allowed:
        violation = PrivilegeViolation(agent, tool, allowed)
        log.error(
            "agent_privilege_denied",
            estimation_id=estimation_id,
            step=step,
            agent=agent,
            tool=tool,
            allowed=sorted(allowed),
            args_digest=digest,
        )
        row = audit(
            agent,
            action,
            step=step,
            estimation_id=estimation_id,
            tool=tool,
            outcome="denied",
            digest=digest,
            summary=str(violation),
            duration_ms=int((perf_counter() - started) * 1000),
        )
        return {"ok": False, "error": "privilege_denied", "summary": str(violation)}, row

    try:
        result = await registry[tool](args)
        outcome = "error" if "error" in result else "ok"
    except Exception as exc:  # noqa: BLE001 - a failing tool must not take the graph down
        result = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:SUMMARY_MAX_CHARS]}"}
        outcome = "error"
    summary = str(result.get("summary") or result.get("error") or "")
    row = audit(
        agent,
        action,
        step=step,
        estimation_id=estimation_id,
        tool=tool,
        outcome=outcome,
        digest=digest,
        summary=summary,
        duration_ms=int((perf_counter() - started) * 1000),
    )
    return result, row
