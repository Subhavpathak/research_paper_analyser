"""Structured outputs.

Every agent returns JSON that is validated against one of these Pydantic
models before it is allowed into the graph state.  The models double as the
schema we show the LLM in the prompt, so the contract is defined exactly once.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Paper metadata
# ---------------------------------------------------------------------------


class PaperMetadata(BaseModel):
    """Bibliographic header of the paper."""

    title: str = Field(description="Full title of the paper, verbatim.")
    authors: list[str] = Field(
        default_factory=list, description="Author names in the order printed."
    )
    year: str | None = Field(
        default=None, description="Publication year as a 4-digit string, or null."
    )
    venue: str | None = Field(
        default=None,
        description="Conference, journal or preprint server (e.g. 'arXiv', 'NeurIPS 2024').",
    )
    doi: str | None = Field(default=None, description="DOI if printed on the paper.")
    arxiv_id: str | None = Field(default=None, description="arXiv identifier if present.")
    keywords: list[str] = Field(default_factory=list, description="Author keywords.")

    @field_validator("year", mode="before")
    @classmethod
    def _coerce_year(cls, v: Any) -> str | None:
        if v is None or v == "":
            return None
        return str(v)


# ---------------------------------------------------------------------------
# Agent 1 — Paper Analyzer
# ---------------------------------------------------------------------------


class Experiment(BaseModel):
    name: str = Field(description="Short name of the experiment or evaluation.")
    setup: str = Field(description="Datasets, baselines and protocol in one or two sentences.")
    result: str = Field(description="What the experiment showed, with numbers when stated.")


class AnalysisOutput(BaseModel):
    """Research methodology and findings extracted from the paper."""

    problem_statement: str = Field(description="The problem the paper attacks, in 1-3 sentences.")
    hypothesis: str = Field(
        description="The central claim or hypothesis the authors set out to establish."
    )
    methodology: str = Field(
        description="How the work is done: model, algorithm, study design, data pipeline."
    )
    datasets: list[str] = Field(default_factory=list, description="Datasets or corpora used.")
    experiments: list[Experiment] = Field(
        default_factory=list, description="Key experiments and their outcomes."
    )
    key_findings: list[str] = Field(
        default_factory=list, description="Main findings, each a standalone sentence."
    )
    limitations: list[str] = Field(
        default_factory=list, description="Limitations acknowledged by the authors."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description=(
            "Short verbatim fragments (max 12 words each) copied from the paper that "
            "support the findings above. Used by the Review Agent for grounding checks."
        ),
    )


# ---------------------------------------------------------------------------
# Agent 2 — Summary Generator
# ---------------------------------------------------------------------------


class SummaryOutput(BaseModel):
    """Executive summary of the paper (150-200 words, enforced by the reviewer)."""

    executive_summary: str = Field(
        description="A single flowing paragraph of 150-200 words: problem, approach, results."
    )
    one_line_takeaway: str = Field(description="The paper in one sentence, under 30 words.")

    @property
    def word_count(self) -> int:
        return len(self.executive_summary.split())


# ---------------------------------------------------------------------------
# Agent 3 — Citation Extractor
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    raw: str = Field(description="The reference string as printed in the paper.")
    authors: str | None = Field(default=None, description="Author list, abbreviated.")
    title: str | None = Field(default=None, description="Title of the cited work.")
    year: str | None = Field(default=None, description="Year of the cited work.")
    venue: str | None = Field(default=None, description="Journal, conference or publisher.")
    is_key: bool = Field(
        default=False,
        description="True when the paper leans on this work (baseline, method it extends, dataset).",
    )
    relevance: str | None = Field(
        default=None, description="One clause on why this reference matters to the paper."
    )

    @field_validator("year", mode="before")
    @classmethod
    def _coerce_year(cls, v: Any) -> str | None:
        if v is None or v == "":
            return None
        return str(v)


class CitationsOutput(BaseModel):
    """All references found, with the influential ones flagged."""

    citations: list[Citation] = Field(default_factory=list)
    key_papers: list[str] = Field(
        default_factory=list,
        description="Titles (or short handles) of the most influential cited works.",
    )
    notes: str | None = Field(
        default=None,
        description="Anything the extractor could not resolve, e.g. a truncated reference list.",
    )

    @property
    def total(self) -> int:
        return len(self.citations)


# ---------------------------------------------------------------------------
# Agent 4 — Key Insights (bonus)
# ---------------------------------------------------------------------------


class InsightsOutput(BaseModel):
    """Actionable takeaways for a practitioner."""

    takeaways: list[str] = Field(
        default_factory=list, description="Practical takeaways a reader can act on."
    )
    implications: list[str] = Field(
        default_factory=list, description="What this changes for the field or for practice."
    )
    applications: list[str] = Field(
        default_factory=list, description="Concrete places this work could be applied."
    )
    open_questions: list[str] = Field(
        default_factory=list, description="Questions the paper leaves unanswered."
    )
    audience: str | None = Field(
        default=None, description="Who should read the full paper, and why."
    )


# ---------------------------------------------------------------------------
# Review Agent
# ---------------------------------------------------------------------------


class RubricScores(BaseModel):
    accuracy: float = Field(ge=0, le=10, description="Faithful to the source paper.")
    completeness: float = Field(ge=0, le=10, description="Covers what the stage is asked to cover.")
    clarity: float = Field(ge=0, le=10, description="Readable and unambiguous.")
    grounding: float = Field(ge=0, le=10, description="Free of unsupported or invented content.")


class ReviewResult(BaseModel):
    """Verdict of the Review Agent on one draft from one sub-agent."""

    stage: str = Field(description="Which agent produced the reviewed draft.")
    attempt: int = Field(default=1, ge=1, description="1-based attempt number.")
    score: float = Field(ge=0, le=10, description="Overall quality score, 1-10.")
    rubric: RubricScores
    verdict: Literal["approve", "revise"] = Field(description="approve or revise.")
    issues: list[str] = Field(
        default_factory=list, description="Concrete problems, most important first."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Statements that do not appear to be supported by the source paper.",
    )
    feedback: str = Field(
        description="Direct, actionable instructions the sub-agent should follow on the retry."
    )
    checks: list[str] = Field(
        default_factory=list,
        description="Deterministic validator results merged into this review by the system.",
    )
    reviewer: str = Field(default="llm", description="'llm', 'validator' or 'llm+validator'.")

    @field_validator("verdict", mode="before")
    @classmethod
    def _normalise_verdict(cls, v: Any) -> Any:
        if isinstance(v, str):
            v = v.strip().lower()
            if v in {"approved", "accept", "pass", "ok"}:
                return "approve"
            if v in {"reject", "retry", "revised", "needs_revision", "fail"}:
                return "revise"
        return v


# ---------------------------------------------------------------------------
# Final deliverable
# ---------------------------------------------------------------------------


class StageReport(BaseModel):
    """Per-stage audit trail that ends up in the brief's appendix."""

    stage: str
    attempts: int = 0
    approved: bool = False
    final_score: float | None = None
    best_score: float | None = None
    accepted_below_threshold: bool = False
    history: list[ReviewResult] = Field(default_factory=list)
    error: str | None = None


class RunStats(BaseModel):
    run_id: str
    provider: str
    model: str
    started_at: str
    finished_at: str | None = None
    duration_seconds: float | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None
    quality_threshold: float = 7.0
    max_retries: int = 2


class ResearchBrief(BaseModel):
    """The complete artefact produced by the Boss Agent."""

    metadata: PaperMetadata
    analysis: AnalysisOutput | None = None
    summary: SummaryOutput | None = None
    citations: CitationsOutput | None = None
    insights: InsightsOutput | None = None
    source: str = ""
    page_count: int | None = None
    stage_reports: list[StageReport] = Field(default_factory=list)
    stats: RunStats | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Prompt-facing schema rendering
# ---------------------------------------------------------------------------


def schema_hint(model: type[BaseModel]) -> str:
    """Compact JSON-schema string to embed in a prompt.

    Pydantic's full JSON schema is verbose and burns context, so we render a
    field/description outline instead — enough for the model to emit the right
    keys without paying for ``$defs`` boilerplate.
    """

    def render(m: type[BaseModel], indent: int = 2) -> list[str]:
        lines: list[str] = []
        pad = " " * indent
        for name, field in m.model_fields.items():
            ann = field.annotation
            desc = field.description or ""
            nested = _nested_model(ann)
            if nested is not None:
                container = "list of objects" if _is_list(ann) else "object"
                lines.append(f'{pad}"{name}": <{container}>  // {desc}')
                lines.extend(render(nested, indent + 2))
            else:
                lines.append(f'{pad}"{name}": <{_type_name(ann)}>  // {desc}')
        return lines

    return "{\n" + "\n".join(render(model)) + "\n}"


def _is_list(ann: Any) -> bool:
    return getattr(ann, "__origin__", None) is list


def _nested_model(ann: Any) -> type[BaseModel] | None:
    args = getattr(ann, "__args__", ())
    candidates = [ann, *args]
    for candidate in candidates:
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None


def _type_name(ann: Any) -> str:
    if _is_list(ann):
        return "list of strings"
    text = str(ann)
    for py, js in (("str", "string"), ("float", "number"), ("int", "number"), ("bool", "boolean")):
        if py in text:
            return js
    return "string"
