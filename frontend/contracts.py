"""Contrato HTTP con el servicio IA.

Copia de los modelos Pydantic y constantes que usa la UI: el frontend no importa código de
``app.*``. Debe mantenerse alineado con ``ai-service/app/domain/schemas/`` (lo comprueba
``ai-service/tests/test_frontend_contracts.py``).
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class ProjectType(str, Enum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(str, Enum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(str, Enum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


OUT_OF_SCOPE_PREFIX = "Out of scope:"


class EstimationRequest(BaseModel):
    description: str = Field(min_length=20, max_length=10000)
    project_type: ProjectType
    detail_level: DetailLevel
    output_format: OutputFormat


class Phase(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    duration_weeks: int = Field(ge=1, le=52)
    cost_eur: int = Field(ge=0, le=1_000_000)
    summary: str = Field(min_length=10, max_length=600)


class EstimationResult(BaseModel):
    summary: str = Field(min_length=10, max_length=1200)
    confidence_pct: int = Field(ge=0, le=100)
    phases: list[Phase] = Field(min_length=1, max_length=8)
    total_duration_weeks: int = Field(ge=1, le=104)
    total_cost_eur: int = Field(ge=0, le=2_000_000)


class EstimationResponse(BaseModel):
    result: EstimationResult
    prompt_version: str
    cached: bool = False


class ConversationalEstimationResponse(EstimationResponse):
    latency_ms: int | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    model: str | None = None
    provider: str | None = None


BossDecision = Literal["accept", "iterate", "synthesize"]


class LLMCallMeta(BaseModel):
    latency_ms: int = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    model: str
    provider: str


class ACBIteration(BaseModel):
    iteration: int = Field(ge=0)
    decision_after: BossDecision
    critic_verdict: str
    critic_confidence: int = Field(ge=0, le=100)
    issue_summary: list[str] = Field(default_factory=list)


class BossTrace(BaseModel):
    iterations: list[ACBIteration] = Field(default_factory=list)
    final_decision: BossDecision
    iterations_run: int = Field(ge=0)
    llm_usage: LLMCallMeta | None = None


class ACBResponse(ConversationalEstimationResponse):
    acb: BossTrace


class PromptPreviewResponse(BaseModel):
    system_prompt: str
    user_prompt: str
