"""Acumulador de tokens y coste POR PETICIÓN HTTP (Sesión 16).

El middleware de ``app/main.py`` abre un acumulador al empezar la petición; cada llamada a un
modelo suma en él, y al terminar se emite UN evento ``request_completed``.

``ContextVar`` es parecido a un ``ThreadLocal`` de Java, pero sigue a la petición también por
tareas asyncio e hilos (``asyncio.to_thread`` COPIA el contexto). Por eso se guarda un objeto
mutable: la copia apunta al mismo objeto, así que lo sumado en un hilo se ve desde el middleware.
Fuera de una petición (scripts, tests) no hay acumulador y registrar no hace nada.
"""

import threading
from contextvars import ContextVar, Token
from dataclasses import dataclass, field


@dataclass
class RequestMetrics:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    model_calls: int = 0
    # Varios hilos de una misma petición pueden sumar a la vez (como `synchronized` en Java)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, tokens_in: int, tokens_out: int, cost_usd: float) -> None:
        with self._lock:
            self.prompt_tokens += tokens_in
            self.completion_tokens += tokens_out
            self.cost_usd += cost_usd
            self.model_calls += 1


_current: ContextVar[RequestMetrics | None] = ContextVar("request_metrics", default=None)


def start_request_metrics() -> tuple[RequestMetrics, Token]:
    metrics = RequestMetrics()
    return metrics, _current.set(metrics)


def end_request_metrics(token: Token) -> None:
    _current.reset(token)


def record_usage(tokens_in: int, tokens_out: int, cost_usd: float) -> None:
    metrics = _current.get()
    if metrics is not None:
        metrics.add(tokens_in, tokens_out, cost_usd)
