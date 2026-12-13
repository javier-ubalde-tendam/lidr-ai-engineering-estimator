"""Service-to-service authentication: header ``X-Service-Token`` (Session 15).

It proves that the CALLER is another service of this deployment (the Streamlit frontend, a script
run by the operator). It is an HTTP middleware, not a router dependency, so it covers every route,
including the ones added later. It is independent from the per-router ``X-API-Key``
(``app/api/security.py``): the token never replaces an API key, secured routers require both.

An empty ``AI_SERVICE_TOKEN`` disables the check (unit tests, ``uvicorn`` on the host).
"""

import secrets
from collections.abc import Awaitable, Callable

import structlog
from fastapi import Request, Response, status
from fastapi.responses import JSONResponse

from app.config import ServiceClientSettings, get_settings

SERVICE_TOKEN_HEADER = "X-Service-Token"

# Healthcheck y documentación OpenAPI: accesibles sin token (comparación exacta, sin prefijos)
_PUBLIC_PATHS = frozenset({"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})

logger = structlog.get_logger(__name__)


def warn_if_service_token_disabled() -> None:
    if not get_settings().AI_SERVICE_TOKEN:
        logger.warning("service_token_disabled", detail="AI_SERVICE_TOKEN is empty")


def service_token_headers() -> dict[str, str]:
    """Cabecera que añaden los clientes HTTP del repo (scripts, evals); vacía si no hay token."""
    token = ServiceClientSettings().AI_SERVICE_TOKEN
    return {SERVICE_TOKEN_HEADER: token} if token else {}


async def service_token_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    expected = get_settings().AI_SERVICE_TOKEN
    if not expected or request.method == "OPTIONS" or request.url.path in _PUBLIC_PATHS:
        return await call_next(request)

    provided = request.headers.get(SERVICE_TOKEN_HEADER)
    # Bytes: compare_digest lanza TypeError con str no ASCII (sería un 500). Las cabeceras HTTP
    # llegan decodificadas como latin-1, así que se comparan los bytes originales
    if provided and secrets.compare_digest(provided.encode("latin-1"), expected.encode("utf-8")):
        return await call_next(request)

    logger.warning(
        "service_token_rejected",
        path=request.url.path,
        method=request.method,
        reason="mismatch" if provided else "missing",
    )
    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={
            "detail": {
                "reason": "invalid_service_token",
                "message": f"Invalid or missing {SERVICE_TOKEN_HEADER} header.",
            }
        },
        headers={"WWW-Authenticate": SERVICE_TOKEN_HEADER},
    )
