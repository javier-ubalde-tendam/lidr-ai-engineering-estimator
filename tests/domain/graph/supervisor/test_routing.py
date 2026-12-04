"""Supervisor routing: LLM choice, legality guard, fallback, step budget, no loops."""

from typing import Any

import pytest
from langgraph.types import Command

from app.domain.graph.supervisor.supervisor import fallback_next, is_legal, supervisor
from tests.domain.graph.helpers import ScriptedSearch
from tests.domain.graph.supervisor.helpers import (
    EDGE_HOURS,
    TRANSCRIPT,
    RoutedLLM,
    make_supervisor_deps,
    new_graph,
    start,
)

pytestmark = pytest.mark.anyio


async def route_once(state: dict[str, Any], llm: RoutedLLM, **settings: Any) -> Command[Any]:
    return await supervisor(state, make_supervisor_deps(llm, ScriptedSearch({}), **settings))  # type: ignore[arg-type]


async def test_a_legal_llm_choice_is_respected() -> None:
    command = await route_once({"transcript": TRANSCRIPT}, RoutedLLM(["requirements_extractor"]))

    assert command.goto == "requirements_extractor"
    record = command.update["routing_history"][0]
    assert record["source"] == "llm"
    assert command.update["supervisor_steps"] == 1


async def test_an_illegal_llm_choice_is_corrected_by_the_ladder() -> None:
    # Nothing exists yet: the generator cannot act
    command = await route_once({"transcript": TRANSCRIPT}, RoutedLLM(["estimate_generator"]))

    assert command.goto == "requirements_extractor"
    assert command.update["routing_history"][0]["source"] == "fallback"
    assert "estimate_generator" in command.update["route_reason"]


async def test_finish_goes_to_the_human_review_gate() -> None:
    command = await route_once({"transcript": TRANSCRIPT}, RoutedLLM(["finish"]))

    assert command.goto == "human_review_gate"
    assert command.update["next_agent"] == "finish"


async def test_an_llm_exception_falls_back_and_the_graph_still_finishes() -> None:
    graph, _, _ = new_graph(route=None)

    result, config = await start(graph)

    snapshot = await graph.aget_state(config)
    assert not snapshot.next
    assert result["status"] == "validated"
    sources = {record["source"] for record in result["routing_history"]}
    assert sources == {"fallback"}
    assert [r["next_agent"] for r in result["routing_history"]] == [
        "requirements_extractor",
        "budget_searcher",
        "estimate_generator",
        "coherence_validator",
        "finish",
    ]


async def test_an_exception_raised_by_the_router_is_audited() -> None:
    graph, _, _ = new_graph(route=[RuntimeError("boom")])

    result, _ = await start(graph)

    routes = [c for c in result["agent_contributions"] if c["agent"] == "supervisor"]
    assert routes and all(c["outcome"] == "error" for c in routes)


async def test_the_step_budget_ends_the_run_with_source_limit() -> None:
    graph, _, _ = new_graph(SUPERVISOR_MAX_STEPS=2)

    result, _ = await start(graph)

    history = result["routing_history"]
    assert [r["step"] for r in history] == [0, 1, 2]
    assert history[-1]["source"] == "limit"
    assert history[-1]["next_agent"] == "finish"
    assert result["supervisor_steps"] == 3


async def test_an_empty_search_does_not_make_the_router_loop() -> None:
    # The router insists on searching again: the legality guard keys on routing history
    route = ["requirements_extractor"] + ["budget_searcher"] * 20
    graph, llm, _ = new_graph(hours={}, route=route)

    result, _ = await start(graph)

    searches = [r for r in result["routing_history"] if r["next_agent"] == "budget_searcher"]
    assert len(searches) == 1
    assert result["budget_matches"] == []
    assert llm.route_calls < 10
    # The estimate still exists (0 h, flagged) and the run ended at the gate
    assert result["estimate"]["total_hours"] == 0


async def test_legality_depends_on_what_exists_and_what_already_ran() -> None:
    empty: dict[str, Any] = {"transcript": TRANSCRIPT}
    assert not is_legal("budget_searcher", empty)
    assert is_legal("finish", empty)
    assert not is_legal("not_an_agent", empty)
    done = {**empty, "routing_history": [{"step": 0, "next_agent": "requirements_extractor"}]}
    assert not is_legal("requirements_extractor", done)
    assert fallback_next(done) == "finish"  # no components yet: nothing else can act


async def test_the_router_receives_a_summary_not_the_transcript() -> None:
    graph, llm, _ = new_graph(hours=EDGE_HOURS)

    await start(graph)

    routed = [c for c in llm.calls if "Estimation state" in c["user_message"]]
    assert routed
    assert all(TRANSCRIPT not in c["user_message"] for c in routed)
