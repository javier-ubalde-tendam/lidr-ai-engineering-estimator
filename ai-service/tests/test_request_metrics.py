"""Sesión 16: acumulador de tokens/coste y evento ``request_completed`` (sin llamadas reales)."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from structlog.testing import capture_logs

from app.dependencies import get_estimation_service
from app.foundation.llm import wrapper
from app.foundation.llm.streaming import tool_json_fragments
from app.foundation.request_metrics import (
    end_request_metrics,
    record_usage,
    start_request_metrics,
)
from app.main import app

client = TestClient(app)

BODY = {
    "description": "Aplicación móvil de reservas para un gimnasio con pagos online",
    "project_type": "mobile_app",
    "detail_level": "summary",
    "output_format": "narrative",
}


def _events(logs: list[dict]) -> list[dict]:
    return [entry for entry in logs if entry["event"] == "request_completed"]


def test_record_usage_outside_a_request_does_nothing() -> None:
    record_usage(10, 5, 0.1)


@pytest.mark.anyio
async def test_usage_recorded_in_threads_is_visible_to_the_request() -> None:
    metrics, token = start_request_metrics()
    await asyncio.gather(*(asyncio.to_thread(record_usage, 10, 5, 0.001) for _ in range(20)))
    end_request_metrics(token)

    assert (metrics.prompt_tokens, metrics.completion_tokens, metrics.model_calls) == (200, 100, 20)
    assert metrics.cost_usd == pytest.approx(0.02)


def test_call_structured_adds_tokens_and_cost(monkeypatch) -> None:
    class Answer(BaseModel):
        text: str

    usage = SimpleNamespace(prompt_tokens=1_000, completion_tokens=500)
    completion = SimpleNamespace(usage=usage, choices=[])
    fake = SimpleNamespace(
        create_with_completion=lambda **_: (Answer(text="ok"), completion)
    )
    monkeypatch.setattr(wrapper, "_structured_client", fake)

    metrics, token = start_request_metrics()
    wrapper.call_structured([], Answer, "gpt-4o-mini", max_retries=0)
    end_request_metrics(token)

    assert (metrics.prompt_tokens, metrics.completion_tokens) == (1_000, 500)
    assert metrics.cost_usd == pytest.approx(0.00045)


def test_one_event_per_request_with_the_route_and_status() -> None:
    with capture_logs() as logs:
        response = client.post("/api/v1/estimate", json={})

    [event] = _events(logs)
    assert response.status_code == 422
    assert event["status"] == 422
    assert event["path"] == "/api/v1/estimate"
    assert event["request_id"] == response.headers["X-Request-ID"]
    assert event["prompt_tokens"] == 0
    assert event["latency_ms"] >= 0


def test_health_is_excluded() -> None:
    with capture_logs() as logs:
        client.get("/health")

    assert _events(logs) == []


class _StreamingService:
    """El modelo falso entrega el ``usage`` en el último chunk, como LiteLLM."""

    settings = SimpleNamespace(PROMPT_VERSION="v1")

    def check_request(self, request) -> None:
        pass

    def estimate_stream(self, request, stats):
        usage = SimpleNamespace(prompt_tokens=300, completion_tokens=200)
        chunks = [SimpleNamespace(choices=[], usage=usage, model="gpt-4o-mini")]
        list(tool_json_fragments(iter(chunks), "openai", "gpt-4o-mini", stats))
        yield "complete", SimpleNamespace(model_dump=lambda mode: {})


def test_streaming_event_is_emitted_after_the_body_with_its_tokens(monkeypatch) -> None:
    monkeypatch.setitem(app.dependency_overrides, get_estimation_service, _StreamingService)

    with capture_logs() as logs:
        response = client.post("/api/v1/estimate/stream", json=BODY)

    assert response.status_code == 200
    [event] = _events(logs)
    assert (event["prompt_tokens"], event["completion_tokens"]) == (300, 200)
    assert event["cost_usd"] > 0


def test_gpt6_uses_response_format_client_and_new_token_limit_name(monkeypatch) -> None:
    class Answer(BaseModel):
        text: str

    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        return Answer(text="ok"), SimpleNamespace(usage=None, choices=[])

    fake = SimpleNamespace(create_with_completion=create)
    monkeypatch.setattr(wrapper, "_json_schema_client", fake)

    wrapper.call_structured(
        [], Answer, "gpt-6.1-terra", max_retries=0, reasoning_effort="medium", max_tokens=100
    )

    assert sent["max_completion_tokens"] == 100
    assert "max_tokens" not in sent
    assert sent["reasoning_effort"] == "medium"
    assert sent["allowed_openai_params"] == ["reasoning_effort"]
