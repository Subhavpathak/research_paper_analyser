"""The specialist sub-agents.

Four workers, one job each, plus a small metadata extractor the Boss Agent runs
during intake:

* :class:`PaperAnalyzerAgent`   — methodology, experiments, findings
* :class:`SummaryGeneratorAgent` — the 150-200 word executive summary
* :class:`CitationExtractorAgent` — the structured reference list
* :class:`KeyInsightsAgent`     — practical takeaways (bonus stage)

Note how little each class contains: the value is in the prompt and in the
context slice it asks for, not in bespoke control flow.
"""

from __future__ import annotations

import json

from ..llm.structured import generate_structured
from ..prompts import (
    ANALYZER_SYSTEM,
    CITATIONS_SYSTEM,
    INSIGHTS_SYSTEM,
    METADATA_SYSTEM,
    SUMMARY_SYSTEM,
    analyzer_user,
    citations_user,
    insights_user,
    metadata_user,
    summary_user,
)
from ..schemas import (
    AnalysisOutput,
    CitationsOutput,
    InsightsOutput,
    PaperMetadata,
    SummaryOutput,
    schema_hint,
)
from ..state import GraphState
from .base import SubAgent


def _dump(model, limit: int = 6000) -> str:
    if model is None:
        return "{}"
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False)[:limit]


# ---------------------------------------------------------------------------


class PaperAnalyzerAgent(SubAgent[AnalysisOutput]):
    """Agent 1 — extracts the scientific skeleton of the paper."""

    stage = "analysis"
    display_name = "Paper Analyzer"
    output_model = AnalysisOutput
    system_prompt = ANALYZER_SYSTEM
    tag = "analyzer"

    def build_user_prompt(self, state: GraphState, schema_text: str) -> str:
        excerpt = self.context.for_analysis(state["sections"])
        return analyzer_user(excerpt, schema_text)


class SummaryGeneratorAgent(SubAgent[SummaryOutput]):
    """Agent 2 — writes the executive summary from the approved analysis."""

    stage = "summary"
    display_name = "Summary Generator"
    output_model = SummaryOutput
    system_prompt = SUMMARY_SYSTEM
    tag = "summarizer"

    def build_user_prompt(self, state: GraphState, schema_text: str) -> str:
        context = self.context.for_summary(state["sections"], _dump(state.get("analysis")))
        return summary_user(context, schema_text)


class CitationExtractorAgent(SubAgent[CitationsOutput]):
    """Agent 3 — structures the reference list and flags the key works."""

    stage = "citations"
    display_name = "Citation Extractor"
    output_model = CitationsOutput
    system_prompt = CITATIONS_SYSTEM
    tag = "citations"

    def build_user_prompt(self, state: GraphState, schema_text: str) -> str:
        context = self.context.for_citations(state["sections"])
        return citations_user(context, schema_text)


class KeyInsightsAgent(SubAgent[InsightsOutput]):
    """Agent 4 (bonus) — turns the approved material into practical takeaways."""

    stage = "insights"
    display_name = "Key Insights"
    output_model = InsightsOutput
    system_prompt = INSIGHTS_SYSTEM
    tag = "insights"

    def build_user_prompt(self, state: GraphState, schema_text: str) -> str:
        summary = state.get("summary")
        context = self.context.for_insights(
            _dump(state.get("analysis")),
            summary.executive_summary if summary else "",
            state["sections"],
        )
        return insights_user(context, schema_text)


# ---------------------------------------------------------------------------


class MetadataExtractor:
    """Reads the bibliographic header. Not a reviewed stage — it is intake.

    Metadata failures are never fatal: a brief with a placeholder title is still
    useful, so the caller falls back to a heuristic title guess.
    """

    display_name = "Metadata Extractor"

    def __init__(self, llm, context, settings) -> None:
        self.llm = llm
        self.context = context
        self.settings = settings

    def run(self, state: GraphState) -> PaperMetadata:
        schema_text = schema_hint(PaperMetadata)
        excerpt = self.context.for_metadata(state["sections"])
        return generate_structured(
            self.llm,
            system=METADATA_SYSTEM,
            user=metadata_user(excerpt, schema_text),
            model=PaperMetadata,
            tag="metadata",
            schema_text=schema_text,
            max_tokens=800,
        )
