"""Private Pydantic I/O models of the LLM nodes. The estimate reuses ``AgentEstimate`` (hours)."""

from typing import Literal

from pydantic import BaseModel, Field


class RequirementsExtraction(BaseModel):
    requirements: list[str] = Field(
        description="Atomic, self-contained project requirements stated in the transcript."
    )


class ComponentModel(BaseModel):
    name: str = Field(description="Short component name, e.g. a payment gateway integration.")
    category: str = Field(description="Broad category, e.g. backend, frontend, integration, data.")


class ComponentClassification(BaseModel):
    components: list[ComponentModel]


class SupervisorDecision(BaseModel):
    """Routing decision of the Session 14 supervisor: who acts next (or ``finish``)."""

    next_agent: Literal[
        "requirements_extractor",
        "budget_searcher",
        "estimate_generator",
        "coherence_validator",
        "finish",
    ] = Field(description="The one specialist that can make progress now, or 'finish'.")
    reason: str = Field(
        description="One line: what the state has, what is missing, why this agent."
    )
    confidence: float | None = Field(
        default=None, ge=0, le=1, description="Optional self-reported certainty of the routing."
    )
