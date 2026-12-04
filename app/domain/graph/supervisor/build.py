"""Wiring of the supervisor graph (Session 14): a star, not a line with more boxes.

```
        START
          |
          v
   +-> supervisor --Command(goto)--+--> requirements_extractor --+
   |                               +--> budget_searcher ---------+
   |                               +--> estimate_generator ------+
   +------- static return edges ---+--> coherence_validator -----+
                                   +--> human_review_gate --> END
```

The ``supervisor -> {agents, gate}`` edges are not in the graph definition: ``Command(goto=...)``
draws them at run time. They are declared in ``destinations`` so compilation and diagrams know them.
No business logic lives here.
"""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.domain.graph.nodes import GraphDependencies
from app.domain.graph.supervisor import agents
from app.domain.graph.supervisor.gate import human_review_gate
from app.domain.graph.supervisor.state import SupervisorState
from app.domain.graph.supervisor.supervisor import GATE_NODE, supervisor

AGENT_NAMES = (
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
)


def build_supervisor_graph(
    checkpointer: BaseCheckpointSaver[Any] | None, deps: GraphDependencies
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the star. A checkpointer is required to pause and resume the human gate."""

    # Closures bind ``deps`` (LangGraph inspects node signatures, so no functools.partial)
    async def _supervisor(state: SupervisorState) -> Any:
        return await supervisor(state, deps)

    async def _extractor(state: SupervisorState) -> dict[str, Any]:
        return await agents.requirements_extractor(state, deps)

    async def _searcher(state: SupervisorState) -> dict[str, Any]:
        return await agents.budget_searcher(state, deps)

    async def _generator(state: SupervisorState) -> dict[str, Any]:
        return await agents.estimate_generator(state, deps)

    async def _validator(state: SupervisorState) -> dict[str, Any]:
        return await agents.coherence_validator(state, deps)

    async def _gate(state: SupervisorState) -> dict[str, Any]:
        return await human_review_gate(state, deps)

    builder = StateGraph(SupervisorState)
    builder.add_node("supervisor", _supervisor, destinations=(*AGENT_NAMES, GATE_NODE))
    builder.add_node("requirements_extractor", _extractor)
    builder.add_node("budget_searcher", _searcher)
    builder.add_node("estimate_generator", _generator)
    builder.add_node("coherence_validator", _validator)
    builder.add_node(GATE_NODE, _gate)

    builder.add_edge(START, "supervisor")
    for name in AGENT_NAMES:
        # Every specialist hands control back to the router: these edges make the graph cyclic
        # (and the step budget mandatory)
        builder.add_edge(name, "supervisor")
    builder.add_edge(GATE_NODE, END)
    return builder.compile(checkpointer=checkpointer)
