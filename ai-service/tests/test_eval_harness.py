"""Sesión 16: puntuación del arnés y agregación del dashboard (sin red ni modelo)."""

import json

import httpx
import pytest

from eval.dashboard import aggregate, decode_log, parse_events, render_html
from eval.run_eval import call_estimate, evaluate_case, load_golden_set, summarise

CASE = {
    "id": "c1",
    "transcript": "x" * 100,
    "expected_engineer_days": 20,
    "acceptable_range": [15, 25],
    "expected_sources_include": ["TASK-1"],
}
ABSTENTION = {"id": "c2", "transcript": "x" * 100, "expect_abstention": True}


def _result(status: int = 200, latency_ms: float = 100, **body) -> dict:
    return {"status": status, "body": body, "latency_ms": latency_ms, "error": None}


def test_golden_set_is_valid_and_has_an_abstention_case() -> None:
    cases = load_golden_set()
    assert len(cases) >= 6
    assert any(case["expect_abstention"] for case in cases)


@pytest.mark.parametrize(("days", "passed"), [(15, True), (25, True), (26, False), (None, False)])
def test_estimation_passes_only_inside_the_range(days, passed) -> None:
    evaluation = evaluate_case(CASE, _result(total_engineer_days=days, confidence="low"))
    assert evaluation["passed"] is passed
    assert evaluation["abs_error"] == (None if days is None else abs(days - 20))


def test_cited_budgets_are_compared_with_the_expected_ones() -> None:
    task = {"grounded": True, "sources": [{"document_id": "TASK-1"}]}
    body = {"total_engineer_days": 20, "modules": [{"tasks": [task]}]}
    evaluation = evaluate_case(CASE, _result(**body))
    assert evaluation["cited_budgets"] == ["TASK-1"]
    assert evaluation["expected_source_hit"] is True


@pytest.mark.parametrize(
    ("confidence", "days", "passed"),
    [("insufficient", None, True), ("insufficient", 40, False), ("low", None, False)],
)
def test_abstention_needs_insufficient_and_no_number(confidence, days, passed) -> None:
    result = _result(total_engineer_days=days, confidence=confidence)
    assert evaluate_case(ABSTENTION, result)["passed"] is passed


def test_http_errors_and_timeouts_are_failures_not_crashes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ai") as client:
        timeout = call_estimate(client, CASE)

    assert evaluate_case(CASE, timeout)["passed"] is False
    assert "ReadTimeout" in evaluate_case(CASE, timeout)["error"]
    assert evaluate_case(ABSTENTION, _result(502, detail="x"))["passed"] is False


def test_summary_metrics() -> None:
    evaluations = [
        evaluate_case(CASE, _result(latency_ms=100, total_engineer_days=22)),
        evaluate_case(CASE, _result(latency_ms=300, total_engineer_days=40)),
        evaluate_case(ABSTENTION, _result(latency_ms=200, confidence="insufficient")),
    ]
    metrics = summarise(evaluations)

    assert metrics["within_range_rate"] == 0.5
    assert metrics["mean_absolute_error"] == 11
    assert metrics["abstention_correct"] is True
    assert metrics["mean_latency_ms"] == 200
    assert metrics["p95_latency_ms"] == 300


def _line(path: str, status: int, latency_ms: int, cost: float) -> str:
    event = {"event": "request_completed", "path": path, "status": status}
    return json.dumps({**event, "latency_ms": latency_ms, "cost_usd": cost, "prompt_tokens": 10})


LOG = "\n".join(
    [
        "INFO:     Uvicorn running",
        "ai-service-1  | " + _line("/a", 200, 100, 0.02),
        _line("/a", 401, 300, 0.0),
        _line("/b", 200, 500, 0.04),
        '{"event": "llm_call_completed"}',
        "{broken request_completed",
    ]
)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_dashboard_reads_powershell_encodings(encoding) -> None:
    assert len(parse_events(decode_log(LOG.encode(encoding)))) == 3


def test_dashboard_aggregates_overall_and_by_endpoint() -> None:
    report = aggregate(parse_events(LOG))
    total = report["overall"]

    assert total["requests"] == 3
    assert total["error_rate"] == pytest.approx(1 / 3)
    assert total["latency_mean_ms"] == 300
    assert total["latency_p95_ms"] == 500
    assert total["cost_per_request_usd"] == pytest.approx(0.02)
    assert list(report["by_path"]) == ["/b", "/a"]
    assert "Latencia p95" in render_html(report)
