"""Shared sub-agent machinery.

Each specialist agent is a thin subclass: it names its stage, its output model
and its system prompt, and it builds its own user prompt from the graph state.
Everything else — schema rendering, revision handling, structured decoding,
logging — happens once, here.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from pydantic import BaseModel

from ..config import Settings
from ..ingest.context import ContextBuilder
from ..llm.base import BaseLLM
from ..llm.structured import generate_structured
from ..logging_utils import get_logger
from ..prompts import revision_block
from ..schemas import schema_hint
from ..state import GraphState, attempts_for, feedback_for

T = TypeVar("T", bound=BaseModel)


class SubAgent(ABC, Generic[T]):
    """A specialist that produces one validated section of the brief."""

    #: Stage key used across state, reviews and the final report.
    stage: str = "base"
    #: Human-facing name shown in logs and the UI.
    display_name: str = "Agent"
    #: Pydantic model this agent must return.
    output_model: type[T]
    #: System prompt from :mod:`rpa.prompts`.
    system_prompt: str = ""
    #: Short tag used in the log trace and by the offline mock provider.
    tag: str = "agent"

    def __init__(self, llm: BaseLLM, context: ContextBuilder, settings: Settings) -> None:
        self.llm = llm
        self.context = context
        self.settings = settings
        self.log = get_logger()

    # -- to implement ------------------------------------------------------
    @abstractmethod
    def build_user_prompt(self, state: GraphState, schema_text: str) -> str:
        """Return the task-specific user prompt (without the revision block)."""

    # -- shared ------------------------------------------------------------
    def run(self, state: GraphState) -> T:
        """Generate (or regenerate) this agent's draft."""
        schema_text = schema_hint(self.output_model)
        attempt = attempts_for(state, self.stage) + 1
        user = self.build_user_prompt(state, schema_text)

        feedback = feedback_for(state, self.stage)
        if feedback:
            previous = state.get(self.stage)
            user += revision_block(
                feedback=feedback,
                previous_draft=_compact(previous),
                attempt=attempt,
            )

        self.log.info(
            f"{self.display_name} generating draft",
            extra={"stage": self.stage, "attempt": attempt, "revision": bool(feedback)},
        )
        return generate_structured(
            self.llm,
            system=self.system_prompt,
            user=user,
            model=self.output_model,
            tag=self.tag,
            schema_text=schema_text,
            max_tokens=self.settings.max_output_tokens,
        )


def _compact(model: BaseModel | None, limit: int = 4000) -> str:
    """Serialise a draft for inclusion in a revision prompt."""
    if model is None:
        return "(no previous draft)"
    try:
        text = json.dumps(model.model_dump(mode="json"), ensure_ascii=False, indent=1)
    except Exception:  # pragma: no cover - defensive
        text = str(model)
    return text[:limit]
