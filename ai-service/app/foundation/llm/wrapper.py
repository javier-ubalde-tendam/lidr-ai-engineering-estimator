"""Wrapper observable para las llamadas estructuradas al LLM (Instructor sobre LiteLLM).

Cada llamada devuelve un `LLMCallMeta` (latencia, tokens, coste, modelo, proveedor) y emite
siempre `llm_call_completed` / `llm_call_failed` con esos mismos seis campos, de modo que el
coste y la latencia de cualquier parte del sistema se pueden agregar desde los logs.
"""

import time
from collections.abc import Iterable
from typing import Any, TypeVar

import instructor
import litellm
import structlog
from instructor.core.exceptions import InstructorRetryException
from litellm import APIError, AuthenticationError, RateLimitError, Timeout
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings
from app.foundation.request_metrics import record_usage

logger = structlog.get_logger(__name__)

# USD por 1M de tokens. Los precios cambian: verificarlos periódicamente en las páginas oficiales
# de precios de OpenAI y Anthropic.
MODEL_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    # Reasoning models of the RAG estimation pipeline (reformulation / generation)
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    # Reemplazos oficiales de gpt-5 / gpt-5-mini (retirados el 2026-12-11)
    "gpt-6.2-sol": {"input": 2.00, "output": 10.00},
    "gpt-6.1-terra": {"input": 1.00, "output": 5.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    # Embeddings: solo tokens de entrada
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}

T = TypeVar("T", bound=BaseModel)

# Envuelve litellm.completion: añade response_model y reintentos con el error de validación.
# Es el único punto de entrada al LLM no-streaming (los tests lo sustituyen aquí).
_structured_client = instructor.from_litellm(litellm.completion)
# gpt-6.x no admite en Chat Completions tools y razonamiento a la vez: se usa `response_format`
_json_schema_client = instructor.from_litellm(litellm.completion, mode=instructor.Mode.JSON_SCHEMA)


def normalise_model_name(model: str) -> str:
    # LiteLLM exige prefijos como "anthropic/" para enrutar; la tabla de precios usa el nombre pelado
    return model.rpartition("/")[2]


def provider_from_model(model: str) -> str:
    name = normalise_model_name(model).lower()
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    return "unknown"


def estimate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    pricing = MODEL_COSTS.get(normalise_model_name(model))
    if pricing is None:
        # 0.0 en vez de fallar: una tabla de precios desactualizada no debe tumbar una petición
        logger.warning("model_cost_unknown", model=model)
        return 0.0
    return round((tokens_in * pricing["input"] + tokens_out * pricing["output"]) / 1_000_000, 6)


class LLMCallMeta(BaseModel):
    latency_ms: int = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    model: str
    provider: str


def sum_call_metas(metas: Iterable[LLMCallMeta]) -> LLMCallMeta:
    """Agrega las llamadas de una misma petición (p. ej. actor + critic del ACB)."""
    metas = list(metas)
    # Si las llamadas usan modelos distintos se listan todos, en orden de aparición y sin repetir
    models = list(dict.fromkeys(m.model for m in metas))
    providers = list(dict.fromkeys(m.provider for m in metas))
    return LLMCallMeta(
        latency_ms=sum(m.latency_ms for m in metas),
        tokens_in=sum(m.tokens_in for m in metas),
        tokens_out=sum(m.tokens_out for m in metas),
        cost_usd=round(sum(m.cost_usd for m in metas), 6),
        model="+".join(models) or "none",
        provider="+".join(providers) or "unknown",
    )


def _meta(model: str, started_at: float, tokens_in: int, tokens_out: int) -> LLMCallMeta:
    return LLMCallMeta(
        latency_ms=int((time.perf_counter() - started_at) * 1000),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=estimate_cost_usd(model, tokens_in, tokens_out),
        model=normalise_model_name(model),
        provider=provider_from_model(model),
    )


def _tokens_from_usage(usage: Any) -> tuple[int, int]:
    # LiteLLM puede no traer `usage`; con reintentos Instructor acumula los tokens de todos los intentos
    return getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0


def build_call_meta(completion: Any, model: str, started_at: float) -> LLMCallMeta:
    """`started_at` es un `time.perf_counter()` tomado justo antes de la llamada."""
    tokens_in, tokens_out = _tokens_from_usage(getattr(completion, "usage", None))
    # Se usa el modelo pedido, no completion.model: éste puede ser un snapshot fechado fuera de la tabla
    return _meta(model, started_at, tokens_in, tokens_out)


def record_embedding_usage(model: str, response: Any) -> None:
    """Suma a la petición en curso los tokens de una llamada de embeddings."""
    tokens = getattr(getattr(response, "usage", None), "prompt_tokens", 0)
    if isinstance(tokens, int) and tokens > 0:  # los clientes falsos de los tests no traen usage
        record_usage(tokens, 0, estimate_cost_usd(model, tokens, 0))


def error_type(error: BaseException | None) -> str:
    # Instructor envuelve el error original en InstructorRetryException: se clasifica por su causa
    if isinstance(error, AuthenticationError):
        return "auth"
    if isinstance(error, RateLimitError):
        return "rate_limit"
    if isinstance(error, Timeout):
        return "timeout"
    if isinstance(error, APIError):
        return "server_error"
    if isinstance(error, ValidationError):
        return "invalid_output"
    return "unknown"


def _api_key_for_model(model: str) -> str | None:
    settings = get_settings()
    return settings.ANTHROPIC_API_KEY if provider_from_model(model) == "anthropic" else settings.OPENAI_API_KEY


def _finish_reason(completion: Any) -> str | None:
    choices = getattr(completion, "choices", None)
    return getattr(choices[0], "finish_reason", None) if choices else None


def call_structured(
    messages: list[dict[str, Any]],
    response_model: type[T],
    model: str,
    *,
    max_retries: int,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    **log_context: Any,
) -> tuple[T, LLMCallMeta]:
    """Llamada estructurada con Instructor; `log_context` (purpose, session_id...) viaja a los logs.

    Si falla registra `llm_call_failed` y relanza la excepción original: cada llamador decide
    su política de fallo (error de negocio, fail-open, valor por defecto...).
    `reasoning_effort` y `max_tokens` solo se envían al proveedor cuando se indican.
    """
    is_gpt6 = normalise_model_name(model).startswith("gpt-6")
    client = _json_schema_client if is_gpt6 else _structured_client
    # Opcionales: los modelos que no razonan rechazan `reasoning_effort`, así que no se manda por defecto
    extra_kwargs: dict[str, Any] = {}
    if reasoning_effort is not None:
        extra_kwargs["reasoning_effort"] = reasoning_effort
        if is_gpt6:
            # Esta versión de LiteLLM no conoce gpt-6.x y rechazaría el parámetro
            extra_kwargs["allowed_openai_params"] = ["reasoning_effort"]
    if max_tokens is not None:
        # gpt-6.x rechaza `max_tokens`: mismo valor con su nombre nuevo
        extra_kwargs["max_completion_tokens" if is_gpt6 else "max_tokens"] = max_tokens
    started_at = time.perf_counter()
    try:
        result, completion = client.create_with_completion(
            model=model,
            api_key=_api_key_for_model(model),
            messages=messages,
            response_model=response_model,
            max_retries=max_retries,
            **extra_kwargs,
        )
    except Exception as exc:
        cause = exc.__cause__ if isinstance(exc, InstructorRetryException) else exc
        tokens_in, tokens_out = _tokens_from_usage(getattr(exc, "total_usage", None))
        meta = _meta(model, started_at, tokens_in, tokens_out)
        record_usage(meta.tokens_in, meta.tokens_out, meta.cost_usd)  # un fallo también se paga
        logger.error(
            "llm_call_failed",
            **meta.model_dump(),
            error_type=error_type(cause),
            error=str(cause),
            attempts=getattr(exc, "n_attempts", 1),
            **log_context,
        )
        raise

    meta = build_call_meta(completion, model, started_at)
    record_usage(meta.tokens_in, meta.tokens_out, meta.cost_usd)
    logger.info("llm_call_completed", **meta.model_dump(), finish_reason=_finish_reason(completion), **log_context)
    return result, meta


class LLMWrapper:
    """Injectable facade over ``call_structured`` (same behaviour, an object the conductor can hold).

    ``primary_model`` follows ``LLM_PROVIDER``; callers may override the model per call.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._fixed_settings = settings

    @property
    def _settings(self) -> Settings:
        return self._fixed_settings or get_settings()

    def model_for_provider(self, provider: str) -> str:
        if provider == "anthropic":
            return f"anthropic/{self._settings.ANTHROPIC_MODEL}"
        return self._settings.OPENAI_MODEL

    def api_key_for_provider(self, provider: str) -> str | None:
        if provider == "anthropic":
            return self._settings.ANTHROPIC_API_KEY
        return self._settings.OPENAI_API_KEY

    @property
    def primary_model(self) -> str:
        return self.model_for_provider(self._settings.LLM_PROVIDER)

    def complete_structured_chat(
        self,
        messages: list[dict[str, Any]],
        response_model: type[T],
        *,
        model: str | None = None,
        max_retries: int | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        **log_context: Any,
    ) -> tuple[T, LLMCallMeta]:
        return call_structured(
            messages,
            response_model,
            model or self.primary_model,
            max_retries=(
                self._settings.STRUCTURED_OUTPUT_MAX_RETRIES if max_retries is None else max_retries
            ),
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            **log_context,
        )

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_message: str,
        response_model: type[T],
        **kwargs: Any,
    ) -> tuple[T, LLMCallMeta]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        return self.complete_structured_chat(messages, response_model, **kwargs)
