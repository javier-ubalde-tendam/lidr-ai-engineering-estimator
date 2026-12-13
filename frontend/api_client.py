"""Único cliente HTTP hacia el servicio IA: todas las llamadas llevan ``X-Service-Token``."""

import httpx

from settings import Settings


def build_client(settings: Settings) -> httpx.Client:
    headers = {}
    if settings.AI_SERVICE_TOKEN:
        headers["X-Service-Token"] = settings.AI_SERVICE_TOKEN
    # Cada llamada fija su propio timeout: el LLM tarda mucho más que los 5 s por defecto
    return httpx.Client(base_url=settings.AI_SERVICE_URL, headers=headers, timeout=30)
