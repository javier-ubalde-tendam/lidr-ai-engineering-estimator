"""frontend/contracts.py is a hand-made copy of the HTTP contract: detect when it drifts."""

import importlib.util
import sys
from enum import Enum
from pathlib import Path

import pytest
from pydantic import BaseModel

from app.domain.schemas import acb, estimation
from app.foundation.llm import wrapper

CONTRACTS_PATH = Path(__file__).resolve().parents[2] / "frontend" / "contracts.py"

MODELS = {
    "EstimationRequest": estimation,
    "Phase": estimation,
    "EstimationResult": estimation,
    "EstimationResponse": estimation,
    "ConversationalEstimationResponse": estimation,
    "PromptPreviewResponse": estimation,
    "ACBIteration": acb,
    "BossTrace": acb,
    "ACBResponse": acb,
    "LLMCallMeta": wrapper,
}
ENUMS = ["ProjectType", "DetailLevel", "OutputFormat"]


def _load_contracts():
    # El frontend no es un paquete del servicio: se carga por ruta
    spec = importlib.util.spec_from_file_location("frontend_contracts", CONTRACTS_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Pydantic resuelve las anotaciones a través de sys.modules
    spec.loader.exec_module(module)
    return module


contracts = _load_contracts()


def _shape(model: type[BaseModel]) -> dict[str, object]:
    # JSON Schema sin textos descriptivos: nombres, tipos, límites y campos obligatorios
    def strip(node: object) -> object:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k not in {"description", "title"}}
        if isinstance(node, list):
            return [strip(item) for item in node]
        return node

    return strip(model.model_json_schema())  # type: ignore[return-value]


@pytest.mark.parametrize("name", MODELS)
def test_model_matches_the_service_schema(name: str) -> None:
    assert _shape(getattr(contracts, name)) == _shape(getattr(MODELS[name], name))


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values_match(name: str) -> None:
    def values(enum: type[Enum]) -> list[str]:
        return [member.value for member in enum]

    assert values(getattr(contracts, name)) == values(getattr(estimation, name))


def test_out_of_scope_prefix_matches() -> None:
    assert contracts.OUT_OF_SCOPE_PREFIX == estimation.OUT_OF_SCOPE_PREFIX
