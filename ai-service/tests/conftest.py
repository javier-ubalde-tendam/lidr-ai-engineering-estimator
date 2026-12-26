import os

import pytest

# Debe ir antes de importar app.*: llm_service lee la config al importarse.
# Asignación directa (no setdefault) para que los tests nunca usen una clave real.
os.environ["LLM_PROVIDER"] = "openai"
os.environ["OPENAI_API_KEY"] = "test-key"
os.environ["PROMPT_VERSION"] = "v1"  # aísla los tests del PROMPT_VERSION del .env local
os.environ["CONVERSATIONAL_PROMPT_VERSION"] = "v4"  # idem para el camino conversacional
os.environ["ANCHOR_DETECTION_MODE"] = "heuristic"  # sin llamadas LLM extra en los tests
os.environ["BOSS_MAX_ITERATIONS"] = "3"
os.environ["STRUCTURED_OUTPUT_MAX_RETRIES"] = "2"
os.environ["LOG_LEVEL"] = "INFO"
# Modelos por defecto de config.py: los tests no dependen de los que elija el .env local
os.environ["GENERATION_MODEL"] = "gpt-5"
os.environ["AGENT_MODEL"] = "gpt-5"
for _name in ("REFORMULATION", "HALLUCINATION_JUDGE", "AUGMENTATION", "GRAPH_GENERATION"):
    os.environ[f"{_name}_MODEL"] = "gpt-5-mini"
os.environ["LOG_FORMAT"] = ""  # el formato del .env local no afecta a los tests
# Claves obviamente falsas: los routers protegidos nunca dependen de las del .env local
os.environ["RETRIEVAL_API_KEY"] = "test-retrieval-key"
os.environ["ESTIMATE_API_KEY"] = "test-estimate-key"
# Control entre servicios desactivado aunque el .env local lo defina; test_service_token lo activa
os.environ["AI_SERVICE_TOKEN"] = ""
# Session 13: tests never open the Postgres checkpointer or export Logfire traces
os.environ["GRAPH_ENABLED"] = "false"
os.environ["LOGFIRE_TOKEN"] = ""
os.environ["LOGFIRE_IGNORE_NO_CONFIG"] = "1"  # spans of un-configured tests are no-ops, silently

from app.api.rate_limiting import limiter
from app.logging_config import configure_logging

# Sin configurar, structlog no filtra por nivel y logger.log(TRACE, ...) lanza KeyError
configure_logging()


@pytest.fixture(autouse=True)
def _reset_rate_limiter() -> None:
    # El limiter es global (en memoria): sin reset, los contadores de un test afectarían a otros
    limiter.reset()


@pytest.fixture
def retrieval_api_key() -> str:
    return os.environ["RETRIEVAL_API_KEY"]


@pytest.fixture
def anyio_backend() -> str:
    # Los tests `async def` (marca anyio) corren solo con asyncio; trio no está instalado
    return "asyncio"