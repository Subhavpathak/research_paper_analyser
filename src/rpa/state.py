"""Graph state.

One ``TypedDict`` shared by every node.  Nodes return *partial* updates and the
reducers below merge them, which keeps each node small (it only declares what
it changed) and makes the state safe to write from concurrent branches if the
graph is ever fanned out.

Design note: drafts, review history, attempt counters and approval flags are
kept as separate keyed dictionaries rather than nested inside one blob, because
the UI, the router and the final report each need a different slice of them.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from .config import Settings
from .ingest.loader import PaperDocument
from .ingest.sections import Sections
from .schemas import (
    AnalysisOutput,
    CitationsOutput,
    InsightsOutput,
    PaperMetadata,
    ResearchBrief,
    ReviewResult,
    SummaryOutput,
)

#: Stage names used as dictionary keys throughout the graph.
STAGES: tuple[str, ...] = ("analysis", "summary", "citations", "insights")


# ---------------------------------------------------------------------------
# Reducers
# ---------------------------------------------------------------------------


def merge_dict(left: dict | None, right: dict | None) -> dict:
    """Shallow merge; the newer update wins on conflict."""
    return {**(left or {}), **(right or {})}


def extend_list(left: list | None, right: list | None) -> list:
    """Append-only list channel (errors, warnings, event log)."""
    return [*(left or []), *(right or [])]


def merge_history(
    left: dict[str, list[ReviewResult]] | None,
    right: dict[str, list[ReviewResult]] | None,
) -> dict[str, list[ReviewResult]]:
    """Merge per-stage review histories by concatenating their lists."""
    merged: dict[str, list[ReviewResult]] = {k: list(v) for k, v in (left or {}).items()}
    for stage, reviews in (right or {}).items():
        merged.setdefault(stage, [])
        merged[stage].extend(reviews)
    return merged


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class GraphState(TypedDict, total=False):
    """Everything the workflow knows about one run."""

    # -- run identity ------------------------------------------------------
    run_id: str
    source: str
    settings: Settings
    started_at: float
    status: str  # running | completed | completed_with_warnings | failed
    current_stage: str

    # -- ingested paper ----------------------------------------------------
    document: PaperDocument
    sections: Sections
    metadata: PaperMetadata | None

    # -- drafts ------------------------------------------------------------
    analysis: AnalysisOutput | None
    summary: SummaryOutput | None
    citations: CitationsOutput | None
    insights: InsightsOutput | None

    # -- quality control ---------------------------------------------------
    reviews: Annotated[dict[str, list[ReviewResult]], merge_history]
    attempts: Annotated[dict[str, int], merge_dict]
    approved: Annotated[dict[str, bool], merge_dict]
    accepted_below_threshold: Annotated[dict[str, bool], merge_dict]
    feedback: Annotated[dict[str, str], merge_dict]
    stage_errors: Annotated[dict[str, str], merge_dict]

    # -- diagnostics -------------------------------------------------------
    errors: Annotated[list[str], extend_list]
    warnings: Annotated[list[str], extend_list]
    events: Annotated[list[dict[str, Any]], extend_list]

    # -- result ------------------------------------------------------------
    brief: ResearchBrief | None


def initial_state(run_id: str, source: str, settings: Settings, started_at: float) -> GraphState:
    return GraphState(
        run_id=run_id,
        source=source,
        settings=settings,
        started_at=started_at,
        status="running",
        current_stage="ingest",
        metadata=None,
        analysis=None,
        summary=None,
        citations=None,
        insights=None,
        reviews={},
        attempts={stage: 0 for stage in STAGES},
        approved={stage: False for stage in STAGES},
        accepted_below_threshold={},
        feedback={},
        stage_errors={},
        errors=[],
        warnings=[],
        events=[],
        brief=None,
    )


# ---------------------------------------------------------------------------
# Small accessors (keep node code readable)
# ---------------------------------------------------------------------------


def attempts_for(state: GraphState, stage: str) -> int:
    return int((state.get("attempts") or {}).get(stage, 0))


def is_approved(state: GraphState, stage: str) -> bool:
    return bool((state.get("approved") or {}).get(stage, False))


def feedback_for(state: GraphState, stage: str) -> str:
    return (state.get("feedback") or {}).get(stage, "")


def history_for(state: GraphState, stage: str) -> list[ReviewResult]:
    return (state.get("reviews") or {}).get(stage, [])


def draft_for(state: GraphState, stage: str) -> Any:
    return state.get({"analysis": "analysis", "summary": "summary", "citations": "citations", "insights": "insights"}[stage])


def event(stage: str, kind: str, **fields: Any) -> dict[str, Any]:
    """Structured event appended to ``state['events']`` for the UI timeline."""
    return {"stage": stage, "kind": kind, **fields}
