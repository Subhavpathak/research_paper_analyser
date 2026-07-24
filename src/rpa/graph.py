"""The LangGraph workflow.

::

    START
      │
      ▼
    ingest ──► metadata ──► analyze ──► review_analysis
                                            │
                        ┌───────────────────┼───────────────────┐
                     retry                approve             fatal
                        │                   │                   │
                        └──► analyze        ▼                   ▼
                                        summarize ──► review_summary ──(retry)┐
                                            │                                 │
                                            ▼                                 │
                                        citations ──► review_citations ──(retry)
                                            │
                                            ▼
                                         insights ──► review_insights ──(retry)
                                            │
                                            ▼
                                         combine ──► END          fail ──► END

Every generator node is paired with a review node, and every review node ends
in a **conditional edge** with three outcomes: send the draft back to the same
generator, move on to the next stage, or abort.  The retry counter lives in the
state (``attempts[stage]``), so the loop is bounded by construction — the Boss
Agent refuses a fourth attempt regardless of what the reviewer says.

Stages run sequentially rather than in parallel.  The brief allows either; this
design was chosen because each stage genuinely consumes the previous one (the
summary is written from the *approved* analysis, insights from the approved
summary), which yields better grounding than three agents guessing from the raw
PDF at once. The state reducers are nevertheless merge-safe, so fanning the
three downstream agents out is a one-line change if latency ever matters more
than grounding.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from .agents.base import SubAgent
from .agents.boss import BossAgent
from .agents.reviewer import ReviewAgent
from .agents.specialists import (
    CitationExtractorAgent,
    KeyInsightsAgent,
    MetadataExtractor,
    PaperAnalyzerAgent,
    SummaryGeneratorAgent,
)
from .config import Settings
from .ingest.context import ContextBuilder
from .ingest.loader import load_paper
from .ingest.sections import split_sections
from .llm.base import BaseLLM
from .logging_utils import get_logger
from .schemas import ReviewResult, RubricScores
from .state import (
    GraphState,
    attempts_for,
    event,
)

# Node names, kept as constants so the UI can label them.
NODE_INGEST = "ingest"
NODE_METADATA = "metadata"
NODE_COMBINE = "combine"
NODE_FAIL = "fail"

#: stage -> (generator node, review node)
STAGE_NODES: dict[str, tuple[str, str]] = {
    "analysis": ("analyze", "review_analysis"),
    "summary": ("summarize", "review_summary"),
    "citations": ("extract_citations", "review_citations"),
    "insights": ("derive_insights", "review_insights"),
}

#: Friendly labels for logs and the Streamlit progress panel.
NODE_LABELS: dict[str, str] = {
    NODE_INGEST: "Loading paper",
    NODE_METADATA: "Reading metadata",
    "analyze": "Paper Analyzer",
    "review_analysis": "Review · analysis",
    "summarize": "Summary Generator",
    "review_summary": "Review · summary",
    "extract_citations": "Citation Extractor",
    "review_citations": "Review · citations",
    "derive_insights": "Key Insights",
    "review_insights": "Review · insights",
    NODE_COMBINE: "Boss Agent · assembling brief",
    NODE_FAIL: "Run failed",
}


# ---------------------------------------------------------------------------
# Node factories
# ---------------------------------------------------------------------------


def make_ingest_node(settings: Settings) -> Callable[[GraphState], dict[str, Any]]:
    """Load the paper (unless one was pre-loaded) and split it into sections."""

    def ingest(state: GraphState) -> dict[str, Any]:
        log = get_logger()
        document = state.get("document")
        if document is None:
            document = load_paper(state["source"], max_chars=settings.max_paper_chars)

        sections = split_sections(document.text)
        warnings: list[str] = []
        if not sections.has_structure:
            warnings.append(
                "No section headings were detected; agents received the full text instead of "
                "targeted excerpts, which can reduce extraction quality."
            )
        if not sections.references:
            warnings.append(
                "No reference list heading was found; citation extraction fell back to the "
                "tail of the document."
            )
        if getattr(document, "truncated", False):
            warnings.append(
                f"The paper was truncated to {settings.max_paper_chars} characters before analysis."
            )

        log.info(
            "Sections detected",
            extra={"sections": sections.detected, "chars": document.char_count},
        )
        return {
            "document": document,
            "sections": sections,
            "current_stage": NODE_INGEST,
            "warnings": warnings,
            "events": [
                event(
                    NODE_INGEST,
                    "completed",
                    pages=document.page_count,
                    chars=document.char_count,
                    sections=sections.detected,
                )
            ],
        }

    return ingest


def make_metadata_node(extractor: MetadataExtractor, boss: BossAgent):
    """Metadata is best-effort: a failure here degrades, it does not abort."""

    def metadata(state: GraphState) -> dict[str, Any]:
        try:
            result = extractor.run(state)
            return {
                "metadata": result,
                "current_stage": NODE_METADATA,
                "events": [event(NODE_METADATA, "completed", title=result.title)],
            }
        except Exception as exc:
            get_logger().warning("Metadata extraction failed", extra={"error": str(exc)[:300]})
            return {
                "metadata": boss.fallback_metadata(state),
                "current_stage": NODE_METADATA,
                "warnings": [f"Metadata extraction failed ({type(exc).__name__}); title was guessed."],
                "events": [event(NODE_METADATA, "degraded", error=str(exc)[:200])],
            }

    return metadata


def make_generate_node(agent: SubAgent):
    """Wrap a sub-agent as a node that records its draft, attempt and errors."""

    def generate(state: GraphState) -> dict[str, Any]:
        stage = agent.stage
        attempt = attempts_for(state, stage) + 1
        started = time.time()
        try:
            draft = agent.run(state)
        except Exception as exc:
            get_logger().error(
                f"{agent.display_name} failed",
                extra={"stage": stage, "attempt": attempt, "error": str(exc)[:400]},
            )
            return {
                stage: None,
                "attempts": {stage: attempt},
                "current_stage": stage,
                "stage_errors": {stage: f"{type(exc).__name__}: {exc}"},
                "events": [event(stage, "error", attempt=attempt, error=str(exc)[:300])],
            }
        return {
            stage: draft,
            "attempts": {stage: attempt},
            "current_stage": stage,
            "stage_errors": {stage: ""},
            "events": [
                event(stage, "draft", attempt=attempt, seconds=round(time.time() - started, 2))
            ],
        }

    return generate


def make_review_node(reviewer: ReviewAgent, boss: BossAgent, stage: str, settings: Settings):
    """Score the current draft, then record approval / feedback / retry budget."""

    def review(state: GraphState) -> dict[str, Any]:
        attempt = attempts_for(state, stage)
        draft = state.get(stage)

        if draft is None:
            error = (state.get("stage_errors") or {}).get(stage) or "generation failed"
            result = ReviewResult(
                stage=stage,
                attempt=max(attempt, 1),
                score=0.0,
                rubric=RubricScores(accuracy=0, completeness=0, clarity=0, grounding=0),
                verdict="revise",
                issues=[f"The agent produced no output: {error}"],
                feedback=(
                    "Your previous attempt failed before producing valid JSON. "
                    "Return a single well-formed JSON object that matches the schema exactly."
                ),
                reviewer="validator",
            )
        else:
            result = reviewer.review(state, stage, draft, attempt)

        approved = result.verdict == "approve"
        exhausted = attempt >= 1 + settings.max_retries
        accept_anyway = (
            not approved and exhausted and settings.accept_best_effort and draft is not None
        )

        update: dict[str, Any] = {
            "reviews": {stage: [result]},
            "approved": {stage: approved},
            "feedback": {stage: "" if approved else result.feedback},
            "current_stage": f"review:{stage}",
            "events": [
                event(
                    stage,
                    "review",
                    attempt=attempt,
                    score=result.score,
                    verdict=result.verdict,
                    issues=result.issues[:4],
                )
            ],
        }
        if accept_anyway:
            update["accepted_below_threshold"] = {stage: True}
            update["warnings"] = [
                f"{stage}: retry budget exhausted at {attempt} attempts; the best draft "
                f"(score {result.score}/10, threshold {settings.quality_threshold}) was accepted."
            ]
        elif not approved and exhausted and draft is None:
            update["errors"] = [
                f"{stage}: no usable output after {attempt} attempts "
                f"({(state.get('stage_errors') or {}).get(stage, 'unknown error')})."
            ]
        return update

    return review


def make_router(boss: BossAgent, stage: str, next_node: str):
    """Conditional edge: retry the generator, move on, or abort the run."""

    def route(state: GraphState) -> str:
        decision = boss.decide(state, stage)
        draft = state.get(stage)

        if decision == "retry":
            return "retry"
        if draft is None and boss.is_fatal(stage):
            return "fail"
        return "next"

    # ``path_map`` keys are what ``route`` returns; values are node names.
    return route, {"retry": STAGE_NODES[stage][0], "next": next_node, "fail": NODE_FAIL}


def make_combine_node(boss: BossAgent):
    def combine(state: GraphState) -> dict[str, Any]:
        brief = boss.combine(state)
        degraded = bool(brief.warnings or brief.errors)
        return {
            "brief": brief,
            "status": "completed_with_warnings" if degraded else "completed",
            "current_stage": NODE_COMBINE,
            "events": [event(NODE_COMBINE, "completed", warnings=len(brief.warnings))],
        }

    return combine


def make_fail_node(boss: BossAgent):
    def fail(state: GraphState) -> dict[str, Any]:
        stage = state.get("current_stage", "unknown")
        get_logger().error("Run aborted", extra={"stage": stage})
        # Still assemble whatever was approved, so the user gets a partial brief.
        brief = boss.combine(state)
        return {
            "brief": brief,
            "status": "failed",
            "current_stage": NODE_FAIL,
            "events": [event(NODE_FAIL, "aborted", failed_at=stage)],
        }

    return fail


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_graph(settings: Settings, llm: BaseLLM):
    """Wire the agents into a compiled LangGraph application."""
    context = ContextBuilder(
        llm,
        token_budget=settings.context_token_budget,
        condense_chunk_tokens=settings.condense_chunk_tokens,
    )
    boss = BossAgent(settings, llm)
    reviewer = ReviewAgent(llm, context, settings)

    analyzer = PaperAnalyzerAgent(llm, context, settings)
    summariser = SummaryGeneratorAgent(llm, context, settings)
    citations = CitationExtractorAgent(llm, context, settings)
    insights = KeyInsightsAgent(llm, context, settings)
    metadata_extractor = MetadataExtractor(llm, context, settings)

    graph = StateGraph(GraphState)

    graph.add_node(NODE_INGEST, make_ingest_node(settings))
    graph.add_node(NODE_METADATA, make_metadata_node(metadata_extractor, boss))
    graph.add_node(NODE_COMBINE, make_combine_node(boss))
    graph.add_node(NODE_FAIL, make_fail_node(boss))

    stages = ["analysis", "summary", "citations"]
    agents = {"analysis": analyzer, "summary": summariser, "citations": citations}
    if settings.enable_insights:
        stages.append("insights")
        agents["insights"] = insights

    for stage in stages:
        generate_name, review_name = STAGE_NODES[stage]
        graph.add_node(generate_name, make_generate_node(agents[stage]))
        graph.add_node(review_name, make_review_node(reviewer, boss, stage, settings))

    # Linear spine
    graph.add_edge(START, NODE_INGEST)
    graph.add_edge(NODE_INGEST, NODE_METADATA)
    graph.add_edge(NODE_METADATA, STAGE_NODES[stages[0]][0])

    # Generator -> reviewer -> (retry | next | fail)
    for index, stage in enumerate(stages):
        generate_name, review_name = STAGE_NODES[stage]
        graph.add_edge(generate_name, review_name)
        next_node = (
            STAGE_NODES[stages[index + 1]][0] if index + 1 < len(stages) else NODE_COMBINE
        )
        route, path_map = make_router(boss, stage, next_node)
        graph.add_conditional_edges(review_name, route, path_map)

    graph.add_edge(NODE_COMBINE, END)
    graph.add_edge(NODE_FAIL, END)

    return graph.compile()


def recursion_limit_for(settings: Settings) -> int:
    """Enough steps for every stage to use its full retry budget, plus slack."""
    stage_count = 4 if settings.enable_insights else 3
    per_stage = 2 * (1 + settings.max_retries)  # generate + review per attempt
    return 2 + stage_count * per_stage + 4
