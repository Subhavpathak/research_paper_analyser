"""Pipeline runner.

A thin, friendly wrapper around the compiled graph so that the CLI, the
Streamlit app and the tests all start a run the same way::

    pipeline = Pipeline(Settings.from_env())
    result = pipeline.run(source="paper.pdf")
    print(result.brief.summary.executive_summary)

``stream()`` yields the state after every node, which is what the UI uses to
show live agent progress and review scores as they land.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .errors import PaperLoadError, RPAError
from .graph import build_graph, recursion_limit_for
from .ingest.loader import PaperDocument
from .llm.base import BaseLLM
from .llm.providers import get_llm
from .logging_utils import get_logger, setup_logging
from .schemas import ResearchBrief
from .state import GraphState, initial_state


@dataclass
class RunResult:
    """Everything a caller needs after a run."""

    brief: ResearchBrief | None
    state: GraphState
    status: str
    run_id: str
    duration_seconds: float

    @property
    def ok(self) -> bool:
        return self.status in {"completed", "completed_with_warnings"} and self.brief is not None


class Pipeline:
    """Owns the LLM client and the compiled graph for one configuration."""

    def __init__(
        self,
        settings: Settings,
        *,
        llm: BaseLLM | None = None,
        configure_logging: bool = True,
        run_id: str | None = None,
    ) -> None:
        settings.validate()
        self.settings = settings
        self.run_id = run_id or uuid.uuid4().hex[:8]
        if configure_logging:
            setup_logging(settings.log_level, settings.log_dir, self.run_id)
        self.log = get_logger()
        self.llm = llm or get_llm(settings)
        self.app = build_graph(settings, self.llm)
        self._config = {"recursion_limit": recursion_limit_for(settings)}

    # ------------------------------------------------------------------
    def _seed(self, source: str | None, document: PaperDocument | None) -> GraphState:
        if not source and document is None:
            raise ValueError("Provide either a source path/URL or a pre-loaded document.")
        state = initial_state(
            run_id=self.run_id,
            source=source or getattr(document, "source", "in-memory document"),
            settings=self.settings,
            started_at=time.time(),
        )
        if document is not None:
            state["document"] = document
        return state

    # ------------------------------------------------------------------
    def stream(
        self,
        source: str | None = None,
        *,
        document: PaperDocument | None = None,
    ) -> Iterator[GraphState]:
        """Yield the full state after each node completes."""
        state = self._seed(source, document)
        self.log.info(
            "Run starting",
            extra={
                "run_id": self.run_id,
                "source": state["source"],
                "provider": self.settings.provider,
                "model": self.llm.model,
                "threshold": self.settings.quality_threshold,
                "max_retries": self.settings.max_retries,
            },
        )
        yield from self.app.stream(state, config=self._config, stream_mode="values")

    # ------------------------------------------------------------------
    def run(
        self,
        source: str | None = None,
        *,
        document: PaperDocument | None = None,
        on_state: Callable[[GraphState], None] | None = None,
    ) -> RunResult:
        """Run the whole workflow and return the assembled brief."""
        started = time.time()
        final: GraphState | dict[str, Any] = {}
        try:
            for snapshot in self.stream(source, document=document):
                final = snapshot
                if on_state is not None:
                    on_state(snapshot)  # type: ignore[arg-type]
        except PaperLoadError:
            raise
        except RPAError as exc:
            self.log.error("Run failed", extra={"error": str(exc)[:400]})
            raise
        except Exception as exc:  # unexpected: log with traceback, then surface
            self.log.exception("Unexpected failure during run")
            raise RPAError(f"{type(exc).__name__}: {exc}") from exc

        duration = round(time.time() - started, 2)
        status = str(final.get("status", "failed"))
        brief = final.get("brief")
        self.log.info(
            "Run finished",
            extra={
                "run_id": self.run_id,
                "status": status,
                "seconds": duration,
                "llm_calls": self.llm.usage.calls,
                "input_tokens": self.llm.usage.input_tokens,
                "output_tokens": self.llm.usage.output_tokens,
                "estimated_cost_usd": self.llm.cost_usd(),
            },
        )
        return RunResult(
            brief=brief,
            state=final,  # type: ignore[arg-type]
            status=status,
            run_id=self.run_id,
            duration_seconds=duration,
        )


def analyse(source: str, settings: Settings | None = None) -> ResearchBrief | None:
    """One-call convenience API for scripts and notebooks."""
    pipeline = Pipeline(settings or Settings.from_env())
    return pipeline.run(source).brief
