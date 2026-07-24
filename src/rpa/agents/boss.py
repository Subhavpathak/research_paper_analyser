"""The Boss Agent — orchestrator.

The Boss owns *policy*, not prompting. LangGraph moves the data; the Boss
decides what should happen next:

* **Intake** — load the paper, split it into sections, pull the metadata.
* **Routing** — after each review, decide ``retry`` / ``proceed`` /
  ``accept_below_threshold``, honouring the retry ceiling so a stubborn agent
  can never loop forever.
* **Failure handling** — decide which failures are fatal.  A dead Paper
  Analyzer stops the run (everything downstream depends on it); a dead Citation
  Extractor degrades the brief and the run continues with a warning.
* **Assembly** — combine the approved outputs, the audit trail and the run
  statistics into one :class:`~rpa.schemas.ResearchBrief`.
"""

from __future__ import annotations

import time
from typing import Literal

from ..config import Settings
from ..llm.base import BaseLLM
from ..logging_utils import get_logger
from ..schemas import (
    PaperMetadata,
    ResearchBrief,
    RunStats,
    StageReport,
)
from ..state import STAGES, GraphState, attempts_for, history_for, is_approved

Decision = Literal["retry", "proceed", "accept_below_threshold"]

#: Stages the brief cannot be built without.
CRITICAL_STAGES: frozenset[str] = frozenset({"analysis"})


class BossAgent:
    """Coordinates the workflow and assembles the deliverable."""

    display_name = "Boss Agent"

    def __init__(self, settings: Settings, llm: BaseLLM) -> None:
        self.settings = settings
        self.llm = llm
        self.log = get_logger()

    # ------------------------------------------------------------------
    # Routing policy
    # ------------------------------------------------------------------
    def decide(self, state: GraphState, stage: str) -> Decision:
        """Decide what to do after a review verdict for ``stage``."""
        if is_approved(state, stage):
            return "proceed"

        attempts = attempts_for(state, stage)
        allowed = 1 + self.settings.max_retries  # first attempt + retries
        if attempts < allowed:
            self.log.info(
                "Boss: sending draft back for revision",
                extra={"stage": stage, "attempt": attempts, "allowed": allowed},
            )
            return "retry"

        if self.settings.accept_best_effort:
            self.log.warning(
                "Boss: retry budget exhausted, accepting best draft with a warning",
                extra={"stage": stage, "attempts": attempts},
            )
            return "accept_below_threshold"

        self.log.error("Boss: retry budget exhausted and best-effort disabled", extra={"stage": stage})
        return "proceed"

    def is_fatal(self, stage: str) -> bool:
        """True when a hard failure in ``stage`` should abort the run."""
        return stage in CRITICAL_STAGES

    # ------------------------------------------------------------------
    # Assembly
    # ------------------------------------------------------------------
    def stage_reports(self, state: GraphState) -> list[StageReport]:
        reports: list[StageReport] = []
        for stage in STAGES:
            if stage == "insights" and not self.settings.enable_insights:
                continue
            history = history_for(state, stage)
            if not history and attempts_for(state, stage) == 0 and stage != "insights":
                continue
            scores = [review.score for review in history]
            reports.append(
                StageReport(
                    stage=stage,
                    attempts=attempts_for(state, stage),
                    approved=is_approved(state, stage),
                    final_score=scores[-1] if scores else None,
                    best_score=max(scores) if scores else None,
                    accepted_below_threshold=bool(
                        (state.get("accepted_below_threshold") or {}).get(stage, False)
                    ),
                    history=history,
                    error=(state.get("stage_errors") or {}).get(stage),
                )
            )
        return reports

    def build_stats(self, state: GraphState) -> RunStats:
        started = float(state.get("started_at") or time.time())
        finished = time.time()
        usage = self.llm.usage
        return RunStats(
            run_id=state.get("run_id", ""),
            provider=self.settings.provider,
            model=self.llm.model,
            started_at=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(started)) + "Z",
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(finished)) + "Z",
            duration_seconds=round(finished - started, 2),
            llm_calls=usage.calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            estimated_cost_usd=self.llm.cost_usd(),
            quality_threshold=self.settings.quality_threshold,
            max_retries=self.settings.max_retries,
        )

    def combine(self, state: GraphState) -> ResearchBrief:
        """Assemble every approved output into the final research brief."""
        document = state.get("document")
        metadata = state.get("metadata") or PaperMetadata(title="Untitled paper")

        brief = ResearchBrief(
            metadata=metadata,
            analysis=state.get("analysis"),
            summary=state.get("summary"),
            citations=state.get("citations"),
            insights=state.get("insights") if self.settings.enable_insights else None,
            source=state.get("source", ""),
            page_count=getattr(document, "page_count", None),
            stage_reports=self.stage_reports(state),
            stats=self.build_stats(state),
            warnings=list(state.get("warnings") or []),
            errors=list(state.get("errors") or []),
        )
        self.log.info(
            "Boss: research brief assembled",
            extra={
                "stages": len(brief.stage_reports),
                "warnings": len(brief.warnings),
                "errors": len(brief.errors),
                "llm_calls": brief.stats.llm_calls if brief.stats else 0,
            },
        )
        return brief

    # ------------------------------------------------------------------
    @staticmethod
    def fallback_metadata(state: GraphState) -> PaperMetadata:
        """Guess a title from the first non-trivial line when extraction fails."""
        sections = state.get("sections")
        raw = getattr(sections, "raw", "") if sections else ""
        for line in raw.splitlines():
            candidate = line.strip()
            if 15 <= len(candidate) <= 200 and not candidate.lower().startswith("arxiv"):
                return PaperMetadata(title=candidate)
        return PaperMetadata(title="Untitled paper")
