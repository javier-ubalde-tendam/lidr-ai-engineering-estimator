"""/v1/estimate/supervisor: start, state, resume, 401/404/409/503 with a real graph on MemorySaver."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.domain.graph.supervisor.helpers import EDGE_HOURS, FULL_HOURS, new_graph

URL = "/v1/estimate/supervisor"
BODY = {"transcript": "The client wants a customer portal with payments. " * 4}
HEADERS = {"X-API-Key": "test-estimate-key"}  # same fake value as tests/conftest.py


@pytest.fixture
def client() -> Iterator[TestClient]:
    previous = (getattr(app.state, "supervisor_graph", None), getattr(app.state, "graph", None))
    yield TestClient(app)
    app.state.supervisor_graph, app.state.graph = previous


def use_graph(hours: dict[str, list[float]]) -> Any:
    graph, _, _ = new_graph(hours=hours)
    app.state.supervisor_graph = graph
    return graph


def test_start_pauses_and_exposes_the_pending_review(client: TestClient) -> None:
    use_graph(EDGE_HOURS)

    response = client.post(URL, json={**BODY, "estimation_id": "est-1"}, headers=HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_human_review"
    assert body["paused"] is True
    assert body["estimate"] is None
    review = body["pending_review"]
    assert review["reasons"] and review["threshold"] == pytest.approx(0.6)
    assert review["proposed_estimate"]["total_hours"] > 0
    assert body["routing_history"] and body["agent_contributions"]


def test_start_without_pause_returns_the_estimate(client: TestClient) -> None:
    use_graph(FULL_HOURS)

    body = client.post(URL, json=BODY, headers=HEADERS).json()

    assert body["status"] == "validated"
    assert body["pending_review"] is None
    assert body["estimate"]["total_hours"] > 0
    assert len(body["estimation_id"]) == 36


def test_state_recovers_the_pause_then_resume_finishes_it(client: TestClient) -> None:
    use_graph(EDGE_HOURS)
    client.post(URL, json={**BODY, "estimation_id": "est-2"}, headers=HEADERS)

    state = client.get(f"{URL}/est-2/state", headers=HEADERS).json()
    assert state["status"] == "awaiting_human_review"

    resumed = client.post(
        f"{URL}/est-2/resume",
        json={
            "decision": "adjust",
            "estimate_overrides": {"components": [{"name": "Payments", "hours": 200}]},
            "note": "n",
        },
        headers=HEADERS,
    )

    assert resumed.status_code == 200
    body = resumed.json()
    assert body["status"] == "validated"
    assert body["paused"] is False
    assert body["estimate"]["total_hours"] == pytest.approx(200.0)
    assert body["human_decision"]["decision"] == "adjust"
    assert body["agent_contributions"][-1]["agent"] == "human"


def test_reject_returns_status_rejected(client: TestClient) -> None:
    use_graph(EDGE_HOURS)
    client.post(URL, json={**BODY, "estimation_id": "est-3"}, headers=HEADERS)

    body = client.post(f"{URL}/est-3/resume", json={"decision": "reject"}, headers=HEADERS).json()

    assert body["status"] == "rejected"
    assert body["estimate"] is not None


def test_a_second_resume_is_a_409(client: TestClient) -> None:
    use_graph(EDGE_HOURS)
    client.post(URL, json={**BODY, "estimation_id": "est-4"}, headers=HEADERS)
    first = client.post(f"{URL}/est-4/resume", json={"decision": "approve"}, headers=HEADERS)
    second = client.post(f"{URL}/est-4/resume", json={"decision": "approve"}, headers=HEADERS)

    assert first.status_code == 200
    assert second.status_code == 409


def test_resume_of_a_run_that_never_paused_is_a_409(client: TestClient) -> None:
    use_graph(FULL_HOURS)
    client.post(URL, json={**BODY, "estimation_id": "est-5"}, headers=HEADERS)

    assert (
        client.post(
            f"{URL}/est-5/resume", json={"decision": "approve"}, headers=HEADERS
        ).status_code
        == 409
    )


def test_unknown_id_is_a_404(client: TestClient) -> None:
    use_graph(EDGE_HOURS)

    resume = client.post(f"{URL}/nope/resume", json={"decision": "approve"}, headers=HEADERS)
    state = client.get(f"{URL}/nope/state", headers=HEADERS)

    assert resume.status_code == 404
    assert state.status_code == 404


def test_requires_the_api_key(client: TestClient) -> None:
    use_graph(EDGE_HOURS)

    assert client.post(URL, json=BODY).status_code == 401
    assert client.post(f"{URL}/x/resume", json={"decision": "approve"}).status_code == 401
    assert client.get(f"{URL}/x/state").status_code == 401


def test_503_when_the_graph_is_not_available(client: TestClient) -> None:
    app.state.supervisor_graph = None

    assert client.post(URL, json=BODY, headers=HEADERS).status_code == 503
    assert client.get(f"{URL}/x/state", headers=HEADERS).status_code == 503
    assert (
        client.post(f"{URL}/x/resume", json={"decision": "approve"}, headers=HEADERS).status_code
        == 503
    )


def test_422_on_invalid_bodies(client: TestClient) -> None:
    use_graph(EDGE_HOURS)

    assert client.post(URL, json={"transcript": "short"}, headers=HEADERS).status_code == 422
    bad = client.post(f"{URL}/x/resume", json={"decision": "maybe"}, headers=HEADERS)
    assert bad.status_code == 422


def test_502_when_the_graph_raises(client: TestClient) -> None:
    class Broken:
        async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom")

    app.state.supervisor_graph = Broken()

    assert client.post(URL, json=BODY, headers=HEADERS).status_code == 502


def test_thread_ids_are_namespaced(client: TestClient) -> None:
    graph = use_graph(EDGE_HOURS)
    client.post(URL, json={**BODY, "estimation_id": "shared"}, headers=HEADERS)

    import asyncio

    plain = asyncio.run(graph.aget_state({"configurable": {"thread_id": "shared"}}))
    namespaced = asyncio.run(graph.aget_state({"configurable": {"thread_id": "s14:shared"}}))

    assert not plain.values
    assert namespaced.values


def test_the_s13_graph_endpoint_is_untouched(client: TestClient) -> None:
    class FakeGraph:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        async def ainvoke(self, state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            self.calls.append(config)
            return {"status": "validated", "estimate": None}

    fake = FakeGraph()
    app.state.graph = fake

    response = client.post(
        "/v1/estimate/graph", json={**BODY, "estimation_id": "g-1"}, headers=HEADERS
    )

    assert response.status_code == 200
    assert response.json()["status"] == "validated"
    # The S13 thread id is NOT namespaced
    assert fake.calls[0] == {"configurable": {"thread_id": "g-1"}}
