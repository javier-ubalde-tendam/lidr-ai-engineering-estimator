"""Builders for the supervisor tests: scripted router, scripted retrieval, ready-made graphs."""

from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from app.config import get_settings
from app.domain.graph import GraphDependencies
from app.domain.graph.schemas import SupervisorDecision
from app.domain.graph.supervisor import build_supervisor_graph
from tests.domain.graph.helpers import (
    TRANSCRIPT,
    ScriptedLLM,
    ScriptedSearch,
    estimate_of,
)

__all__ = [
    "COMPONENTS",
    "EDGE_HOURS",
    "FULL_HOURS",
    "TRANSCRIPT",
    "RoutedLLM",
    "make_supervisor_deps",
    "new_graph",
    "start",
]

COMPONENTS = [("Payments", "backend"), ("Reporting", "data")]
# Both components have precedent -> grounded 2/2, confidence 1.0, the gate does not pause
FULL_HOURS = {"Payments": [100.0, 120.0], "Reporting": [40.0]}
# Reporting has no precedent -> grounded 1/2 -> confidence 0.5 (< 0.6): the gate pauses
EDGE_HOURS = {"Payments": [100.0, 120.0]}

LADDER = ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator"]


class RoutedLLM(ScriptedLLM):
    """``ScriptedLLM`` plus a scripted router.

    ``route`` is the list of ``next_agent`` values (or exceptions) it answers in order; the last
    item repeats when the list runs out. ``route=None`` simulates an LLM that is down.
    """

    def __init__(self, route: list[str | Exception] | None = None) -> None:
        super().__init__(estimate_of(("Payments", 1.0, [])), COMPONENTS)
        self.route = route
        self.route_calls = 0

    def complete_structured(
        self, *, system_prompt: str, user_message: str, response_model: type, **kwargs: Any
    ) -> tuple[Any, None]:
        if response_model is not SupervisorDecision:
            return super().complete_structured(
                system_prompt=system_prompt,
                user_message=user_message,
                response_model=response_model,
                **kwargs,
            )
        self.calls.append({"model": response_model, "user_message": user_message, **kwargs})
        self.route_calls += 1
        if self.route is None:
            raise RuntimeError("router LLM is down")
        item = self.route[min(self.route_calls - 1, len(self.route) - 1)]
        if isinstance(item, Exception):
            raise item
        return SupervisorDecision(next_agent=item, reason=f"scripted -> {item}"), None  # type: ignore[arg-type]


def make_supervisor_deps(
    llm: RoutedLLM, search: ScriptedSearch, **settings_update: Any
) -> GraphDependencies:
    settings = get_settings().model_copy(update=settings_update)
    return GraphDependencies(
        llm_wrapper=llm,  # type: ignore[arg-type]
        search_backend=search,
        settings=settings,
    )


def new_graph(
    hours: dict[str, list[float]] = FULL_HOURS,
    route: list[str | Exception] | None | str = "ladder",
    **settings_update: Any,
) -> tuple[Any, RoutedLLM, ScriptedSearch]:
    """Supervisor graph on a ``MemorySaver``. ``route="ladder"`` = the LLM follows the ladder."""
    script = [*LADDER, "finish"] if route == "ladder" else route
    llm = RoutedLLM(script)  # type: ignore[arg-type]
    search = ScriptedSearch(hours)
    graph = build_supervisor_graph(
        MemorySaver(), make_supervisor_deps(llm, search, **settings_update)
    )
    return graph, llm, search


async def start(graph: Any, thread: str = "t-1") -> tuple[dict[str, Any], Any]:
    config: Any = {"configurable": {"thread_id": thread}}
    result = await graph.ainvoke({"transcript": TRANSCRIPT, "estimation_id": thread}, config)
    return result, config
