import logging

import structlog

from app.config import get_settings

# Nivel personalizado por debajo de DEBUG (10), para logs muy verbosos (ej. volcar cada chunk)
TRACE = 5
logging.addLevelName(TRACE, "TRACE")


def configure_logging() -> None:
    settings = get_settings()
    logging.basicConfig(format="%(message)s", level=settings.LOG_LEVEL)

    # JSON en producción (fácil de parsear por herramientas de logs); consola legible en desarrollo.
    # LOG_FORMAT=json lo fuerza también en desarrollo
    force_json = settings.LOG_FORMAT.lower() == "json"
    renderer = (
        structlog.processors.JSONRenderer()
        if force_json or settings.APP_ENV == "production"
        else structlog.dev.ConsoleRenderer()
    )
    # La consola pinta las trazas sola; en JSON forzado hay que convertirlas a texto
    exception_processors = [structlog.processors.format_exc_info] if force_json else []

    structlog.configure(
        # Sin esto, structlog no filtra por nivel: imprimiría TRACE/DEBUG igual con LOG_LEVEL=INFO
        wrapper_class=structlog.make_filtering_bound_logger(settings.LOG_LEVEL),
        processors=[
            # Añade al log lo ligado con bind_contextvars (p. ej. request_id del middleware)
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            *exception_processors,
            renderer,
        ],
    )