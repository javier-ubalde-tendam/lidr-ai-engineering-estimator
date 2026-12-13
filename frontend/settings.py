"""Configuración del frontend: solo variables de entorno. No hay claves de LLM aquí."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    AI_SERVICE_URL: str
    AI_SERVICE_TOKEN: str
    ESTIMATE_API_KEY: str


def get_settings() -> Settings:
    return Settings(
        AI_SERVICE_URL=os.environ.get("AI_SERVICE_URL") or "http://localhost:8000",
        AI_SERVICE_TOKEN=os.environ.get("AI_SERVICE_TOKEN", ""),
        ESTIMATE_API_KEY=os.environ.get("ESTIMATE_API_KEY", ""),
    )
