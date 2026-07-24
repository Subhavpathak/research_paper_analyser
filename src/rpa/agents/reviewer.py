"""The Review Agent — quality control.

Reviewing with an LLM alone has a well-known failure mode: the judge is
agreeable, and it cannot count.  So every draft passes through two layers:

1. **Deterministic validators** (this module, no tokens spent).  They check the
   things code checks better than a model: word counts, empty required fields,
   whether the "verbatim" evidence fragments actually occur in the paper,
   whether extracted references actually appear in the reference list.  A
   failed hard check *caps* the achievable score, which forces a retry no
   matter how enthusiastic the judge is.

2. **The LLM reviewer**, which scores accuracy, completeness, clarity and
   grounding against a source excerpt, lists issues, flags unsupported claims
   and writes actionable feedback for the agent that must fix the draft.

The two are merged into one :class:`~rpa.schemas.ReviewResult`.  If the LLM
call fails outright, the validators alone still produce a verdict, so quality
control degrades rather than disappears.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..config import Settings
from ..ingest.context import ContextBuilder
from ..ingest.sections import Sections, split_references
from ..llm.base import BaseLLM
from ..llm.structured import generate_structured
from ..logging_utils import get_logger
from ..prompts import REVIEWER_SYSTEM, STAGE_BRIEFS, reviewer_user
from ..schemas import (
    AnalysisOutput,
    CitationsOutput,
    InsightsOutput,
    ReviewResult,
    RubricScores,
    SummaryOutput,
    schema_hint,
)
from ..state import GraphState

SUMMARY_MIN_WORDS = 150
SUMMARY_MAX_WORDS = 200

#: Phrases that signal a filler "insight" with no information content.
_VAGUE_PHRASES = (
    "more research is needed",
    "further research",
    "could be useful",
    "may be beneficial",
    "in the future",
    "it depends",
)


@dataclass
class ValidatorOutcome:
    """Result of the deterministic pass over one draft."""

    notes: list[str]
    score_cap: float | None = None  # highest overall score this draft may receive

    def merge(self, other: ValidatorOutcome) -> ValidatorOutcome:
        caps = [c for c in (self.score_cap, other.score_cap) if c is not None]
        return ValidatorOutcome(
            notes=[*self.notes, *other.notes],
            score_cap=min(caps) if caps else None,
        )


class ReviewAgent:
    """Scores a draft and decides whether it may proceed."""

    display_name = "Review Agent"

    def __init__(self, llm: BaseLLM, context: ContextBuilder, settings: Settings) -> None:
        self.llm = llm
        self.context = context
        self.settings = settings
        self.log = get_logger()

    # ------------------------------------------------------------------
    def review(self, state: GraphState, stage: str, draft, attempt: int) -> ReviewResult:
        sections: Sections = state["sections"]
        outcome = validate(stage, draft, sections)
        excerpt = self.context.grounding_excerpt(sections, stage)
        threshold = self.settings.quality_threshold
        schema_text = schema_hint(ReviewResult)

        try:
            result = generate_structured(
                self.llm,
                system=REVIEWER_SYSTEM,
                user=reviewer_user(
                    stage=stage,
                    stage_brief=STAGE_BRIEFS.get(stage, ""),
                    draft_json=json.dumps(draft.model_dump(mode="json"), ensure_ascii=False)[:8000],
                    source_excerpt=excerpt,
                    threshold=threshold,
                    validator_notes="\n".join(f"- {note}" for note in outcome.notes),
                    schema_text=schema_text,
                ),
                model=ReviewResult,
                tag=f"review:{stage}",
                schema_text=schema_text,
                max_tokens=1200,
            )
            reviewer = "llm+validator" if outcome.notes else "llm"
        except Exception as exc:
            # Quality control must not take the run down with it.
            self.log.warning(
                "LLM reviewer unavailable; falling back to deterministic checks",
                extra={"stage": stage, "error": str(exc)[:300]},
            )
            fallback_score = outcome.score_cap if outcome.score_cap is not None else 7.5
            result = ReviewResult(
                stage=stage,
                attempt=attempt,
                score=fallback_score,
                rubric=RubricScores(
                    accuracy=fallback_score,
                    completeness=fallback_score,
                    clarity=fallback_score,
                    grounding=fallback_score,
                ),
                verdict="approve" if fallback_score >= threshold else "revise",
                issues=list(outcome.notes),
                feedback=(
                    "Automated reviewer was unavailable; only deterministic checks ran. "
                    + (" ".join(outcome.notes) if outcome.notes else "No structural problems found.")
                ),
                reviewer="validator",
            )

        # Deterministic checks override an over-generous judge.
        final_score = float(result.score)
        if outcome.score_cap is not None:
            final_score = min(final_score, outcome.score_cap)
        verdict = "approve" if final_score >= threshold else "revise"

        # The judge may have been happy while a validator failed. The agent must
        # be told what actually blocked it, so the checks are folded into the
        # feedback whenever the draft is going back for revision.
        feedback = result.feedback
        if verdict == "revise" and outcome.notes:
            feedback = (
                f"{feedback.strip()}\n\nAutomated checks that must be satisfied:\n"
                + "\n".join(f"- {note}" for note in outcome.notes)
            ).strip()

        result = result.model_copy(
            update={
                "stage": stage,
                "attempt": attempt,
                "score": round(final_score, 2),
                "verdict": verdict,
                "feedback": feedback,
                "checks": outcome.notes,
                "reviewer": result.reviewer if result.reviewer == "validator" else reviewer,
                "issues": _dedupe([*result.issues, *outcome.notes]),
            }
        )

        self.log.info(
            f"Review complete: {stage}",
            extra={
                "stage": stage,
                "attempt": attempt,
                "score": result.score,
                "verdict": result.verdict,
                "issues": len(result.issues),
                "reviewer": result.reviewer,
            },
        )
        return result


# ---------------------------------------------------------------------------
# Deterministic validators
# ---------------------------------------------------------------------------


def validate(stage: str, draft, sections: Sections) -> ValidatorOutcome:
    """Dispatch to the validator for ``stage``."""
    if isinstance(draft, AnalysisOutput):
        return _validate_analysis(draft, sections)
    if isinstance(draft, SummaryOutput):
        return _validate_summary(draft)
    if isinstance(draft, CitationsOutput):
        return _validate_citations(draft, sections)
    if isinstance(draft, InsightsOutput):
        return _validate_insights(draft)
    return ValidatorOutcome(notes=[])


def _validate_analysis(draft: AnalysisOutput, sections: Sections) -> ValidatorOutcome:
    notes: list[str] = []
    cap: float | None = None

    if not draft.key_findings:
        notes.append("No key findings were extracted.")
        cap = 5.0
    if len(draft.methodology.split()) < 15:
        notes.append("Methodology is too thin to be useful (under 15 words).")
        cap = min(cap or 10, 6.0)
    if not draft.experiments:
        notes.append("No experiments were extracted; check the results section.")
        cap = min(cap or 10, 6.5)

    # Grounding: the 'evidence' fragments must genuinely occur in the paper.
    if draft.evidence:
        haystack = _normalise(sections.raw)
        matched = sum(1 for fragment in draft.evidence if _normalise(fragment)[:60] in haystack)
        ratio = matched / len(draft.evidence)
        notes.append(
            f"Evidence grounding: {matched}/{len(draft.evidence)} quoted fragments "
            f"were found verbatim in the paper."
        )
        if ratio < 0.5:
            notes.append("Most evidence fragments do not appear in the paper — likely fabricated.")
            cap = min(cap or 10, 4.0)
        elif ratio < 0.8:
            cap = min(cap or 10, 6.5)
    else:
        notes.append("No evidence fragments supplied, so grounding could not be verified.")
        cap = min(cap or 10, 6.5)

    return ValidatorOutcome(notes=notes, score_cap=cap)


def _validate_summary(draft: SummaryOutput) -> ValidatorOutcome:
    notes: list[str] = []
    cap: float | None = None
    words = draft.word_count

    notes.append(f"Executive summary length: {words} words (required {SUMMARY_MIN_WORDS}-{SUMMARY_MAX_WORDS}).")
    if words < SUMMARY_MIN_WORDS or words > SUMMARY_MAX_WORDS:
        notes.append(
            f"Length requirement violated: rewrite to land between {SUMMARY_MIN_WORDS} "
            f"and {SUMMARY_MAX_WORDS} words."
        )
        # Hard requirement from the spec: cap below any sensible threshold.
        cap = 5.0

    if "\n" in draft.executive_summary.strip() or draft.executive_summary.strip().startswith("-"):
        notes.append("Summary must be a single paragraph, not a list.")
        cap = min(cap or 10, 6.0)
    if len(draft.one_line_takeaway.split()) > 30:
        notes.append("One-line takeaway exceeds 30 words.")
        cap = min(cap or 10, 6.5)

    return ValidatorOutcome(notes=notes, score_cap=cap)


def _validate_citations(draft: CitationsOutput, sections: Sections) -> ValidatorOutcome:
    notes: list[str] = []
    cap: float | None = None

    if not draft.citations:
        notes.append("No citations were extracted.")
        return ValidatorOutcome(notes=notes, score_cap=4.0)

    reference_block = sections.references or sections.raw[-20000:]
    haystack = _normalise(reference_block)
    matched = sum(1 for citation in draft.citations if _fingerprint(citation.raw) in haystack)
    ratio = matched / len(draft.citations)
    notes.append(
        f"Reference grounding: {matched}/{len(draft.citations)} extracted entries were "
        f"located in the paper's reference block."
    )
    if ratio < 0.5:
        notes.append("Over half the references could not be matched to the source — likely invented.")
        cap = 4.0
    elif ratio < 0.8:
        cap = 6.5

    # Completeness: compare against a rough count of entries in the raw block.
    expected = len(split_references(sections.references)) if sections.references else 0
    if expected >= 5:
        notes.append(f"Reference block appears to contain about {expected} entries.")
        if len(draft.citations) < expected * 0.6:
            notes.append(
                f"Only {len(draft.citations)} of roughly {expected} references were extracted; "
                "continue through the whole list."
            )
            cap = min(cap or 10, 6.0)

    if not any(citation.is_key for citation in draft.citations):
        notes.append("No reference was flagged as key.")
        cap = min(cap or 10, 6.5)

    return ValidatorOutcome(notes=notes, score_cap=cap)


def _validate_insights(draft: InsightsOutput) -> ValidatorOutcome:
    notes: list[str] = []
    cap: float | None = None

    if len(draft.takeaways) < 3:
        notes.append("Fewer than three takeaways were produced.")
        cap = 6.0

    vague = [
        item
        for item in [*draft.takeaways, *draft.implications]
        if any(phrase in item.lower() for phrase in _VAGUE_PHRASES)
    ]
    if vague:
        notes.append(f"{len(vague)} item(s) are generic filler; replace them with specific claims.")
        cap = min(cap or 10, 6.0)

    if not draft.applications:
        notes.append("No concrete applications were listed.")
        cap = min(cap or 10, 6.5)

    return ValidatorOutcome(notes=notes, score_cap=cap)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace for fuzzy matching."""
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _fingerprint(reference: str, length: int = 40) -> str:
    """A short normalised prefix of a reference, used for containment checks."""
    return _normalise(reference)[:length].strip()


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            output.append(item.strip())
    return output
