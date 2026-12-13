"""POST /api/v1/estimate/prompt-preview: read-only render of the estimation prompts."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.dependencies import get_estimation_service
from app.domain.estimation_service import EstimationService
from app.domain.schemas.estimation import EstimationRequest
from app.foundation.prompts.loader import render_estimation_prompt
from app.main import app

URL = "/api/v1/estimate/prompt-preview"
BODY = {
    "description": "Aplicación móvil de reservas para un gimnasio con pagos online",
    "project_type": "mobile_app",
    "detail_level": "summary",
    "output_format": "narrative",
}


class _NoCalls:
    """Cualquier acceso al cliente del LLM haría fallar el test."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"the preview must not call the LLM ({name})")


@pytest.fixture
def client() -> Iterator[TestClient]:
    service = EstimationService(
        openai_client=_NoCalls(),
        llm_wrapper=_NoCalls(),  # type: ignore[arg-type]
        exact_cache=_NoCalls(),  # type: ignore[arg-type]
        semantic_cache=_NoCalls(),  # type: ignore[arg-type]
        settings=get_settings(),
    )
    app.dependency_overrides[get_estimation_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_preview_returns_the_rendered_prompts(client: TestClient) -> None:
    response = client.post(URL, json={**BODY, "prompt_version": "v2"})

    assert response.status_code == 200
    system_prompt, user_prompt = render_estimation_prompt(EstimationRequest(**BODY), "v2")
    assert response.json() == {"system_prompt": system_prompt, "user_prompt": user_prompt}


def test_preview_defaults_to_the_configured_version(client: TestClient) -> None:
    response = client.post(URL, json=BODY)

    assert response.status_code == 200
    _, user_prompt = render_estimation_prompt(EstimationRequest(**BODY), get_settings().PROMPT_VERSION)
    assert response.json()["user_prompt"] == user_prompt


@pytest.mark.parametrize("version", ["v999", "../v1", "latest"])
def test_preview_rejects_unknown_versions(client: TestClient, version: str) -> None:
    assert client.post(URL, json={**BODY, "prompt_version": version}).status_code == 422
