"""Least privilege (enforced), audit rows and the keyed reducers."""

from typing import Any

import pytest
import structlog
from langgraph.graph import END, START, StateGraph

from app.domain.graph.supervisor import agents
from app.domain.graph.supervisor.privilege import (
    AGENT_PRIVILEGES,
    allowed_tools,
    args_digest,
    guarded_dispatch,
)
from app.domain.graph.supervisor.state import (
    SupervisorState,
    append_contributions,
    append_routing,
)
from tests.domain.graph.helpers import ScriptedSearch
from tests.domain.graph.supervisor.helpers import (
    COMPONENTS,
    FULL_HOURS,
    TRANSCRIPT,
    RoutedLLM,
    make_supervisor_deps,
)

pytestmark = pytest.mark.anyio


class SpyRegistry(dict[str, Any]):
    """Registry of fake tools that records which ones were really executed."""

    def __init__(self) -> None:
        super().__init__()
        self.executed: list[str] = []
        for name in ("search_budgets", "calculate_estimate", "validate_estimate"):
            self[name] = self._tool(name)

    def _tool(self, name: str) -> Any:
        async def tool(args: dict[str, Any]) -> dict[str, Any]:
            self.executed.append(name)
            return {"summary": f"{name} ran"}

        return tool


def spy_on_real_tools(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Wrap the real registry so every executed tool name is recorded."""
    executed: list[str] = []
    real_build = agents.build_tool_registry

    def build(backend: Any) -> dict[str, Any]:
        wrapped: dict[str, Any] = {}
        for name, tool in real_build(backend).items():

            async def spy(args: dict[str, Any], _name: str = name, _tool: Any = tool) -> Any:
                executed.append(_name)
                return await _tool(args)

            wrapped[name] = spy
        return wrapped

    monkeypatch.setattr(agents, "build_tool_registry", build)
    return executed


STATE: dict[str, Any] = {
    "transcript": TRANSCRIPT,
    "estimation_id": "e-1",
    "supervisor_steps": 1,
    "components": [{"name": "Payments", "category": "backend"}],
    "budget_matches": [
        {"component": "Payments", "reference_budget_id": "B-1", "amount": 100.0, "distance": 0.1}
    ],
}


def deps() -> Any:
    return make_supervisor_deps(RoutedLLM(None), ScriptedSearch(FULL_HOURS))


def test_the_privilege_table_matches_the_design() -> None:
    assert AGENT_PRIVILEGES == {
        "supervisor": frozenset(),
        "requirements_extractor": frozenset(),
        "budget_searcher": frozenset({"search_budgets"}),
        "estimate_generator": frozenset({"calculate_estimate"}),
        "coherence_validator": frozenset({"validate_estimate"}),
    }
    assert allowed_tools("unknown_agent") == frozenset()


async def test_each_agent_only_invokes_its_own_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    executed = spy_on_real_tools(monkeypatch)
    d = deps()

    await agents.budget_searcher(STATE, d)
    assert executed == ["search_budgets"]
    executed.clear()

    generated = await agents.estimate_generator(STATE, d)
    assert executed == ["calculate_estimate"]
    executed.clear()

    await agents.coherence_validator({**STATE, "estimate": generated["estimate"]}, d)
    assert executed == ["validate_estimate"]


async def test_the_extractor_uses_no_tool_at_all(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(backend: Any) -> Any:
        raise AssertionError("the extractor must not touch the tool registry")

    monkeypatch.setattr(agents, "build_tool_registry", forbidden)
    llm = RoutedLLM(None)
    search = ScriptedSearch(FULL_HOURS)
    d = make_supervisor_deps(llm, search)

    update = await agents.requirements_extractor(
        {"transcript": TRANSCRIPT, "supervisor_steps": 1}, d
    )

    assert search.queries == []
    assert update["components"] == [{"name": n, "category": c} for n, c in COMPONENTS]
    assert {row["tool"] for row in update["agent_contributions"]} == {None}


async def test_a_denied_tool_is_not_executed_and_is_recorded() -> None:
    registry = SpyRegistry()

    with structlog.testing.capture_logs() as logs:
        result, row = await guarded_dispatch(
            "budget_searcher",
            "calculate_estimate",
            {"x": 1},
            step=2,
            estimation_id="e-1",
            registry=registry,
        )

    assert registry.executed == []
    assert result["error"] == "privilege_denied"
    assert row["outcome"] == "denied"
    assert row["tool"] == "calculate_estimate"
    assert row["args_digest"] == args_digest({"x": 1})
    events = {entry["event"]: entry for entry in logs}
    assert events["agent_privilege_denied"]["log_level"] == "error"
    assert events["agent_action"]["outcome"] == "denied"


async def test_an_agent_without_tools_is_denied_everything() -> None:
    registry = SpyRegistry()

    for agent in ("requirements_extractor", "supervisor", "ghost"):
        _, row = await guarded_dispatch(
            agent, "search_budgets", {}, step=0, estimation_id=None, registry=registry
        )
        assert row["outcome"] == "denied"
    assert registry.executed == []


async def test_a_denied_row_survives_in_the_graph_state() -> None:
    registry = SpyRegistry()

    async def rogue(state: SupervisorState) -> dict[str, Any]:
        _, row = await guarded_dispatch(
            "coherence_validator",
            "search_budgets",
            {"query": "anything at all"},
            step=0,
            estimation_id="e-1",
            registry=registry,
        )
        return {"agent_contributions": [row]}

    builder = StateGraph(SupervisorState)
    builder.add_node("rogue", rogue)
    builder.add_edge(START, "rogue")
    builder.add_edge("rogue", END)

    result = await builder.compile().ainvoke({"transcript": TRANSCRIPT})

    assert [c["outcome"] for c in result["agent_contributions"]] == ["denied"]
    assert registry.executed == []


async def test_a_failing_tool_becomes_an_error_row_not_an_exception() -> None:
    async def broken(args: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("tool exploded")

    result, row = await guarded_dispatch(
        "budget_searcher",
        "search_budgets",
        {},
        step=0,
        estimation_id="e-1",
        registry={"search_budgets": broken},
    )

    assert row["outcome"] == "error"
    assert "tool exploded" in row["summary"]
    assert result["ok"] is False


async def test_agent_action_events_always_carry_the_same_keys() -> None:
    registry = SpyRegistry()
    with structlog.testing.capture_logs() as logs:
        await guarded_dispatch(
            "budget_searcher",
            "search_budgets",
            {"q": 1},
            step=1,
            estimation_id="e",
            registry=registry,
        )
        await guarded_dispatch(
            "budget_searcher", "validate_estimate", {}, step=1, estimation_id="e", registry=registry
        )
        await agents.requirements_extractor(
            {"transcript": TRANSCRIPT, "estimation_id": "e", "supervisor_steps": 1},
            make_supervisor_deps(RoutedLLM(None), ScriptedSearch({})),
        )

    actions = [entry for entry in logs if entry["event"] == "agent_action"]
    assert len(actions) == 4  # tool ok, tool denied, two model calls
    expected = {
        "estimation_id", "step", "agent", "action", "tool", "outcome", "args_digest", "result_summary",
    }  # fmt: skip
    for entry in actions:
        assert expected <= set(entry)
        assert entry["estimation_id"] == "e"


def test_same_tool_with_different_arguments_in_one_step_is_kept_apart() -> None:
    base = {"step": 1, "agent": "budget_searcher", "action": "tool:search_budgets"}
    rows = [
        {**base, "args_digest": args_digest({"query": "payments"}), "outcome": "ok"},
        {**base, "args_digest": args_digest({"query": "reporting"}), "outcome": "ok"},
    ]

    assert len(append_contributions([], rows)) == 2


def test_re_emitting_the_same_row_does_not_duplicate_it() -> None:
    row = {"step": 1, "agent": "a", "action": "x", "args_digest": "abc", "outcome": "ok"}

    merged = append_contributions([row], [dict(row)])

    assert merged == [row]
    assert append_routing([{"step": 0, "next_agent": "a"}], [{"step": 0, "next_agent": "a"}]) == [
        {"step": 0, "next_agent": "a"}
    ]
    assert len(append_routing([{"step": 0}], [{"step": 1}])) == 2
