"""Human review gate: pure trigger conditions and pause/resume on a MemorySaver."""

from collections import Counter
from typing import Any

import pytest
from langgraph.types import Command

from app.config import get_settings
from app.domain.graph.supervisor.agents import _is_out_of_range
from app.domain.graph.supervisor.gate import apply_decision, review_reasons
from tests.domain.graph.supervisor.helpers import EDGE_HOURS, new_graph, start

pytestmark = pytest.mark.anyio

SETTINGS = get_settings().model_copy(
    update={"SUPERVISOR_CONFIDENCE_THRESHOLD": 0.6, "SUPERVISOR_MIN_GROUNDED_RATIO": 0.5}
)
TWO = [{"name": "A", "category": "x"}, {"name": "B", "category": "x"}]


def test_no_condition_means_no_pause() -> None:
    state: Any = {
        "components": TWO,
        "confidence": 0.9,
        "out_of_range": False,
        "grounded_components": 2,
    }
    assert review_reasons(state, SETTINGS) == []
    assert review_reasons({}, SETTINGS) == []


def test_low_confidence_triggers_alone() -> None:
    state: Any = {
        "components": TWO,
        "confidence": 0.59,
        "out_of_range": False,
        "grounded_components": 2,
    }
    reasons = review_reasons(state, SETTINGS)
    assert len(reasons) == 1 and "confidence" in reasons[0]


def test_out_of_range_triggers_alone() -> None:
    state: Any = {
        "components": TWO,
        "confidence": 0.9,
        "out_of_range": True,
        "grounded_components": 2,
    }
    reasons = review_reasons(state, SETTINGS)
    assert len(reasons) == 1 and "range" in reasons[0]


def test_no_precedent_triggers_alone() -> None:
    state: Any = {
        "components": TWO,
        "confidence": 0.9,
        "out_of_range": False,
        "grounded_components": 0,
    }
    reasons = review_reasons(state, SETTINGS)
    assert len(reasons) == 1 and "0/2" in reasons[0]


def test_review_reasons_is_deterministic() -> None:
    state: Any = {
        "components": TWO,
        "confidence": 0.1,
        "out_of_range": True,
        "grounded_components": 0,
    }
    assert review_reasons(state, SETTINGS) == review_reasons(state, SETTINGS)
    assert len(review_reasons(state, SETTINGS)) == 3


def test_out_of_range_fact_uses_the_configurable_factor() -> None:
    state: Any = {"budget_matches": [{"component": "A", "amount": 100.0, "distance": 0.1}]}
    estimate = {"components": [{"name": "A", "hours": 200.0}]}
    assert _is_out_of_range(state, estimate, 1.5) is True
    assert _is_out_of_range(state, estimate, 2.5) is False
    assert _is_out_of_range(state, {"components": [{"name": "Z", "hours": 1.0}]}, 1.5) is False


def test_apply_decision_rejects_unknown_values() -> None:
    with pytest.raises(ValueError):
        apply_decision({"components": [], "total_hours": 0}, {"decision": "maybe"})


async def test_a_clean_run_is_not_paused() -> None:
    graph, _, _ = new_graph()

    result, config = await start(graph)

    assert not (await graph.aget_state(config)).next
    assert result["status"] == "validated"
    assert result["needs_human_review"] is False
    assert "human_decision" not in result


async def paused_run() -> tuple[Any, Any, dict[str, Any]]:
    graph, _, _ = new_graph(hours=EDGE_HOURS)
    result, config = await start(graph)
    return graph, config, result


async def test_the_run_pauses_at_the_gate_with_the_proposal() -> None:
    graph, config, result = await paused_run()

    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("human_review_gate",)
    assert result["__interrupt__"][0].value["gate"] == "human_review"
    payload = result["__interrupt__"][0].value
    assert payload["confidence"] == pytest.approx(0.5)
    assert payload["threshold"] == pytest.approx(0.6)
    assert payload["estimate"]["total_hours"] == pytest.approx(126.5)
    assert payload["routing_history"]
    # Nothing was written by the gate before the interrupt
    assert "human_decision" not in snapshot.values
    assert not [c for c in snapshot.values["agent_contributions"] if c["agent"] == "human"]


async def resume(graph: Any, config: Any, decision: dict[str, Any]) -> dict[str, Any]:
    return await graph.ainvoke(Command(resume=decision), config)


async def test_approve_validates_and_keeps_the_estimate() -> None:
    graph, config, _ = await paused_run()
    proposed = (await graph.aget_state(config)).values["estimate"]

    final = await resume(graph, config, {"decision": "approve", "note": "ok"})

    assert final["status"] == "validated"
    assert final["estimate"] == proposed
    assert final["human_decision"]["decision"] == "approve"
    assert not (await graph.aget_state(config)).next


async def test_adjust_merges_the_hours_and_recomputes_the_total() -> None:
    graph, config, _ = await paused_run()
    overrides = {
        "components": [{"name": "Payments", "hours": 200.0}, {"name": "Reporting", "hours": 30.0}]
    }

    final = await resume(graph, config, {"decision": "adjust", "estimate_overrides": overrides})

    hours = {c["name"]: c["hours"] for c in final["estimate"]["components"]}
    assert hours == {"Payments": 200.0, "Reporting": 30.0}
    assert final["estimate"]["total_hours"] == pytest.approx(230.0)
    # The references of each component are preserved
    payments = next(c for c in final["estimate"]["components"] if c["name"] == "Payments")
    assert payments["reference_budget_ids"]
    assert final["status"] == "validated"


async def test_reject_keeps_the_estimate_as_evidence() -> None:
    graph, config, _ = await paused_run()
    proposed = (await graph.aget_state(config)).values["estimate"]

    final = await resume(graph, config, {"decision": "reject", "note": "no"})

    assert final["status"] == "rejected"
    assert final["estimate"] == proposed
    assert final["human_decision"]["note"] == "no"


async def test_resuming_does_not_duplicate_audit_rows() -> None:
    graph, config, _ = await paused_run()
    before = (await graph.aget_state(config)).values["agent_contributions"]
    routing_before = (await graph.aget_state(config)).values["routing_history"]

    final = await resume(graph, config, {"decision": "approve"})

    rows = final["agent_contributions"]
    keys = [(r["step"], r["agent"], r["action"], r["args_digest"]) for r in rows]
    assert max(Counter(keys).values()) == 1
    assert rows[: len(before)] == before
    assert len(rows) == len(before) + 1
    assert rows[-1]["agent"] == "human"
    assert final["routing_history"] == routing_before
