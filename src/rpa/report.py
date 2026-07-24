"""Rendering the research brief.

Two artefacts come out of every run:

* ``<slug>.md`` — the human deliverable, ordered exactly as the brief requires
  (metadata → analysis → summary → citations → insights), with a quality-control
  appendix so a reader can see how much to trust each section;
* ``<slug>.json`` — the same content as structured data, for anything that
  wants to consume the brief programmatically.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence

from .schemas import ResearchBrief, StageReport

_STAGE_TITLES = {
    "analysis": "Paper Analyzer",
    "summary": "Summary Generator",
    "citations": "Citation Extractor",
    "insights": "Key Insights",
}


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def render_markdown(brief: ResearchBrief, *, include_appendix: bool = True) -> str:
    """Render the brief as Markdown."""
    out: list[str] = []
    meta = brief.metadata

    out.append(f"# Research Brief — {meta.title}")
    out.append("")
    out.append(f"*Generated {brief.generated_at} · source: `{brief.source or 'n/a'}`*")
    out.append("")

    # 1. Metadata ---------------------------------------------------------
    out.append("## 1. Paper metadata")
    out.append("")
    rows = [
        ("Title", meta.title),
        ("Authors", ", ".join(meta.authors) if meta.authors else "—"),
        ("Year", meta.year or "—"),
        ("Venue", meta.venue or "—"),
        ("DOI", meta.doi or "—"),
        ("arXiv ID", meta.arxiv_id or "—"),
        ("Keywords", ", ".join(meta.keywords) if meta.keywords else "—"),
        ("Pages", str(brief.page_count) if brief.page_count else "—"),
    ]
    out.append("| Field | Value |")
    out.append("| --- | --- |")
    out.extend(f"| {label} | {_escape_cell(value)} |" for label, value in rows)
    out.append("")

    # 3 (rendered second for readability). Executive summary --------------
    out.append("## 2. Executive summary")
    out.append("")
    if brief.summary:
        out.append(brief.summary.executive_summary.strip())
        out.append("")
        out.append(f"**In one line:** {brief.summary.one_line_takeaway.strip()}")
        out.append("")
        out.append(f"*Word count: {brief.summary.word_count}*")
    else:
        out.append("_The Summary Generator did not produce an approved summary for this run._")
    out.append("")

    # 2. Research analysis -------------------------------------------------
    out.append("## 3. Research analysis")
    out.append("")
    if brief.analysis:
        analysis = brief.analysis
        out.append("### Problem statement")
        out.append("")
        out.append(analysis.problem_statement.strip())
        out.append("")
        out.append("### Hypothesis / central claim")
        out.append("")
        out.append(analysis.hypothesis.strip())
        out.append("")
        out.append("### Methodology")
        out.append("")
        out.append(analysis.methodology.strip())
        out.append("")
        if analysis.datasets:
            out.append("### Datasets")
            out.append("")
            out.extend(_bullets(analysis.datasets))
            out.append("")
        if analysis.experiments:
            out.append("### Key experiments")
            out.append("")
            out.append("| Experiment | Setup | Result |")
            out.append("| --- | --- | --- |")
            for experiment in analysis.experiments:
                out.append(
                    f"| {_escape_cell(experiment.name)} | {_escape_cell(experiment.setup)} "
                    f"| {_escape_cell(experiment.result)} |"
                )
            out.append("")
        if analysis.key_findings:
            out.append("### Main findings")
            out.append("")
            out.extend(_bullets(analysis.key_findings))
            out.append("")
        if analysis.limitations:
            out.append("### Limitations acknowledged by the authors")
            out.append("")
            out.extend(_bullets(analysis.limitations))
            out.append("")
    else:
        out.append("_The Paper Analyzer did not produce an approved analysis for this run._")
        out.append("")

    # 4. Citations ---------------------------------------------------------
    out.append("## 4. Citations and references")
    out.append("")
    if brief.citations and brief.citations.citations:
        citations = brief.citations
        out.append(f"**{citations.total} references extracted.**")
        out.append("")
        if citations.key_papers:
            out.append("**Key related work**")
            out.append("")
            out.extend(_bullets(citations.key_papers))
            out.append("")
        out.append("| # | Reference | Year | Key |")
        out.append("| --- | --- | --- | --- |")
        for index, citation in enumerate(citations.citations, start=1):
            label = citation.title or citation.raw
            authors = f"{citation.authors}. " if citation.authors else ""
            venue = f" *{citation.venue}*" if citation.venue else ""
            out.append(
                f"| {index} | {_escape_cell(authors + label + venue)} "
                f"| {citation.year or '—'} | {'★' if citation.is_key else ''} |"
            )
        out.append("")
        if citations.notes:
            out.append(f"> **Extractor note:** {citations.notes}")
            out.append("")
    else:
        out.append("_No references were extracted for this run._")
        out.append("")

    # 5. Key insights ------------------------------------------------------
    out.append("## 5. Key insights")
    out.append("")
    if brief.insights:
        insights = brief.insights
        blocks = (
            ("Practical takeaways", insights.takeaways),
            ("Implications", insights.implications),
            ("Potential applications", insights.applications),
            ("Open questions", insights.open_questions),
        )
        for title, items in blocks:
            if items:
                out.append(f"### {title}")
                out.append("")
                out.extend(_bullets(items))
                out.append("")
        if insights.audience:
            out.append(f"**Who should read the full paper:** {insights.audience}")
            out.append("")
    else:
        out.append("_The Key Insights agent was disabled or produced no approved output._")
        out.append("")

    # Appendix -------------------------------------------------------------
    if include_appendix:
        out.extend(_render_appendix(brief))

    return "\n".join(out).rstrip() + "\n"


def _render_appendix(brief: ResearchBrief) -> list[str]:
    out: list[str] = ["---", "", "## Appendix — quality control", ""]

    if brief.stage_reports:
        out.append("| Stage | Attempts | Final score | Best score | Status |")
        out.append("| --- | --- | --- | --- | --- |")
        for report in brief.stage_reports:
            out.append(
                f"| {_STAGE_TITLES.get(report.stage, report.stage)} | {report.attempts} "
                f"| {_fmt_score(report.final_score)} | {_fmt_score(report.best_score)} "
                f"| {_status_label(report)} |"
            )
        out.append("")

        out.append("### Iteration history")
        out.append("")
        for report in brief.stage_reports:
            out.append(f"**{_STAGE_TITLES.get(report.stage, report.stage)}**")
            out.append("")
            if not report.history:
                out.append("- No review was recorded.")
                out.append("")
                continue
            for review in report.history:
                out.append(
                    f"- Attempt {review.attempt}: **{review.score}/10** ({review.verdict}) — "
                    f"accuracy {review.rubric.accuracy}, completeness {review.rubric.completeness}, "
                    f"clarity {review.rubric.clarity}, grounding {review.rubric.grounding}"
                )
                for issue in review.issues[:5]:
                    out.append(f"    - {issue}")
            out.append("")

    if brief.warnings:
        out.append("### Warnings")
        out.append("")
        out.extend(_bullets(brief.warnings))
        out.append("")
    if brief.errors:
        out.append("### Errors")
        out.append("")
        out.extend(_bullets(brief.errors))
        out.append("")

    stats = brief.stats
    if stats:
        out.append("### Run statistics")
        out.append("")
        cost = (
            f"${stats.estimated_cost_usd:.4f}" if stats.estimated_cost_usd is not None else "n/a"
        )
        out.append("| Metric | Value |")
        out.append("| --- | --- |")
        out.extend(
            [
                f"| Run ID | `{stats.run_id}` |",
                f"| Provider / model | {stats.provider} / `{stats.model}` |",
                f"| Duration | {stats.duration_seconds}s |",
                f"| LLM calls | {stats.llm_calls} |",
                f"| Tokens in / out | {stats.input_tokens} / {stats.output_tokens} |",
                f"| Estimated cost | {cost} |",
                f"| Quality threshold | {stats.quality_threshold}/10 |",
                f"| Max retries per agent | {stats.max_retries} |",
            ]
        )
        out.append("")

    return out


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def save_brief(
    brief: ResearchBrief,
    output_dir: str,
    basename: str | None = None,
    formats: Sequence[str] = ("md", "json"),
) -> dict[str, str]:
    """Write the requested artefacts and return ``{format: path}``."""
    os.makedirs(output_dir, exist_ok=True)
    stem = basename or slugify(brief.metadata.title) or "research-brief"
    written: dict[str, str] = {}

    if "md" in formats:
        markdown_path = os.path.join(output_dir, f"{stem}.md")
        with open(markdown_path, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(brief))
        written["md"] = markdown_path

    if "json" in formats:
        json_path = os.path.join(output_dir, f"{stem}.json")
        with open(json_path, "w", encoding="utf-8") as handle:
            handle.write(brief.to_json())
        written["json"] = json_path

    return written


def slugify(text: str, max_length: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:max_length].strip("-")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bullets(items: Iterable[str]) -> list[str]:
    return [f"- {str(item).strip()}" for item in items if str(item).strip()]


def _escape_cell(value: str) -> str:
    return re.sub(r"\s+", " ", str(value)).replace("|", "\\|").strip()


def _fmt_score(score: float | None) -> str:
    return f"{score:.1f}" if isinstance(score, (int, float)) else "—"


def _status_label(report: StageReport) -> str:
    if report.error:
        return "failed"
    if report.accepted_below_threshold:
        return "accepted below threshold"
    return "approved" if report.approved else "not approved"
