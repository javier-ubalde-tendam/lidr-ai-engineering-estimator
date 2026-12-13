"""X-Service-Token: the middleware that only lets other services of the deployment in."""

from collections.abc import Iterator

import pytest
import structlog
from fastapi.testclient import TestClient

from app.api.service_token import service_token_headers, warn_if_service_token_disabled
from app.main import app

TOKEN = "test-service-token"
HEADERS = {"X-Service-Token": TOKEN}
# Ruta protegida y barata: valida el body (422) sin llegar a ningún proveedor
PROTECTED = "/api/v1/estimate"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("AI_SERVICE_TOKEN", TOKEN)
    yield TestClient(app)


def test_health_does_not_require_the_token(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_api_documentation_does_not_require_the_token(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 200


def test_options_requests_are_not_rejected(client: TestClient) -> None:
    assert client.options(PROTECTED).status_code != 401


def test_protected_route_without_token_is_401(client: TestClient) -> None:
    with structlog.testing.capture_logs() as logs:
        response = client.post(PROTECTED, json={})

    assert response.status_code == 401
    assert response.json()["detail"]["reason"] == "invalid_service_token"
    assert response.headers["WWW-Authenticate"] == "X-Service-Token"
    assert response.headers["X-Request-ID"]
    rejected = [log for log in logs if log["event"] == "service_token_rejected"]
    assert [(log["path"], log["method"], log["reason"]) for log in rejected] == [
        (PROTECTED, "POST", "missing")
    ]


def test_wrong_token_is_401_and_is_never_logged(client: TestClient) -> None:
    with structlog.testing.capture_logs() as logs:
        response = client.post(PROTECTED, json={}, headers={"X-Service-Token": "wrong-secret"})

    assert response.status_code == 401
    assert any(log.get("reason") == "mismatch" for log in logs)
    assert "wrong-secret" not in str(logs)
    assert TOKEN not in str(logs)


def test_non_ascii_token_is_401_not_500(client: TestClient) -> None:
    response = client.post(PROTECTED, json={}, headers={"X-Service-Token": "clavé".encode()})

    assert response.status_code == 401


def test_valid_token_reaches_the_route(client: TestClient) -> None:
    # 422 = la petición pasó el middleware y llegó a la validación del body
    assert client.post(PROTECTED, json={}, headers=HEADERS).status_code == 422


@pytest.mark.parametrize("path", ["/v1/retrieval/search", "/v1/estimate/from-transcript"])
def test_token_does_not_replace_the_api_key(client: TestClient, path: str) -> None:
    response = client.post(path, json={}, headers=HEADERS)

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key."


def test_empty_token_disables_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_SERVICE_TOKEN", "")
    with structlog.testing.capture_logs() as logs:
        warn_if_service_token_disabled()

    assert TestClient(app).post(PROTECTED, json={}).status_code == 422
    assert [log["event"] for log in logs] == ["service_token_disabled"]


def test_clients_send_the_header_only_when_the_token_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_SERVICE_TOKEN", TOKEN)
    assert service_token_headers() == HEADERS

    monkeypatch.setenv("AI_SERVICE_TOKEN", "")
    assert service_token_headers() == {}
