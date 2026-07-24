"""The workflow itself: routing, retries, budgets and failure handling.

Every test runs the *real* compiled LangGraph app against a scripted mock
provider, so the conditional edges, the retry counters and the Boss Agent's
policy are all genuinely exercised.
"""

from __future__ import annotations

import json

import pytest

from rpa.ingest.loader import load_inline_text
from rpa.llm.mock_script import DEFAULT_SCRIPT
from rpa.pipeline import Pipeline
from rpa.samples import SAMPLE_PAPER_TEXT


@pytest.fixture
def document():
    return load_inline_text(SAMPLE_PAPER_TEXT)


def run(settings, llm, document):
    pipeline = Pipeline(settings, llm=llm, configure_logging=False, run_id="test")
    return pipeline.run(document=document)


def report_for(brief, stage):
    return next(report for report in brief.stage_reports if report.stage == stage)


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------


def test_full_run_produces_a_complete_brief(settings, make_llm, document):
    result = run(settings, make_llm(), document)

    assert result.ok
    assert result.status == "completed"
    brief = result.brief
    assert brief.metadata.title.startswith("Adaptive Token Pruning")
    assert brief.analysis is not None
    assert brief.summary is not None
    assert brief.citations is not None and brief.citations.total == 12
    assert brief.insights is not None
    assert brief.errors == []


def test_every_stage_is_reviewed_and_approved_once(settings, make_llm, document):
    brief = run(settings, make_llm(), document).brief

    assert {report.stage for report in brief.stage_reports} == {
        "analysis",
        "summary",
        "citations",
        "insights",
    }
    for report in brief.stage_reports:
        assert report.attempts == 1
        assert report.approved
        assert len(report.history) == 1
        assert report.history[0].score >= settings.quality_threshold


def test_run_statistics_are_recorded(settings, make_llm, document):
    brief = run(settings, make_llm(), document).brief
    stats = brief.stats

    # 1 metadata + 4 drafts + 4 reviews
    assert stats.llm_calls == 9
    assert stats.input_tokens > 0 and stats.output_tokens > 0
    assert stats.quality_threshold == 7.0
    assert stats.max_retries == 2


# --------------------------------------------------------------------------
# Review-driven iteration
# --------------------------------------------------------------------------


def test_a_low_scoring_draft_is_sent_back_and_recovers(settings, make_llm, document):
    """A too-short summary trips the word-count validator, then the retry fixes it."""
    too_short = json.dumps(
        {
            "executive_summary": "The paper prunes tokens and gets faster. " * 4,
            "one_line_takeaway": "Pruning helps.",
        }
    )
    llm = make_llm({"summarizer": [too_short, DEFAULT_SCRIPT["summarizer"][0]]})

    brief = run(settings, llm, document).brief
    report = report_for(brief, "summary")

    assert report.attempts == 2
    assert report.approved
    assert len(report.history) == 2
    assert report.history[0].verdict == "revise"
    assert report.history[0].score <= 5.0
    assert report.history[1].verdict == "approve"
    assert not report.accepted_below_threshold


def test_the_reviewers_feedback_reaches_the_retry(settings, make_llm, document):
    too_short = json.dumps(
        {"executive_summary": "Far too short.", "one_line_takeaway": "Short."}
    )
    llm = make_llm({"summarizer": [too_short, DEFAULT_SCRIPT["summarizer"][0]]})
    run(settings, llm, document)

    summariser_prompts = [prompt for tag, prompt in llm.calls if tag == "summarizer"]
    assert len(summariser_prompts) == 2
    assert "REVISION REQUEST" in summariser_prompts[1]
    assert "Length requirement violated" in summariser_prompts[1]
    assert "YOUR PREVIOUS DRAFT" in summariser_prompts[1]


def test_retry_budget_is_enforced_and_best_effort_is_accepted(settings, make_llm, document):
    """An agent that never improves is stopped after 1 + max_retries attempts."""
    always_short = json.dumps(
        {"executive_summary": "Still much too short.", "one_line_takeaway": "Short."}
    )
    llm = make_llm({"summarizer": [always_short]})

    result = run(settings, llm, document)
    report = report_for(result.brief, "summary")

    assert report.attempts == 1 + settings.max_retries  # 3
    assert not report.approved
    assert report.accepted_below_threshold
    assert result.status == "completed_with_warnings"
    assert any("retry budget exhausted" in warning for warning in result.brief.warnings)
    # The run still completes: later stages ran and the brief was assembled.
    assert result.brief.citations is not None


def test_strict_mode_does_not_accept_below_threshold(settings, make_llm, document):
    strict = settings.with_overrides(accept_best_effort=False)
    always_short = json.dumps(
        {"executive_summary": "Still much too short.", "one_line_takeaway": "Short."}
    )
    result = run(strict, make_llm({"summarizer": [always_short]}), document)

    report = report_for(result.brief, "summary")
    assert not report.approved
    assert not report.accepted_below_threshold


def test_the_loop_cannot_run_forever(settings, make_llm, document):
    """Every stage failing its validator still terminates within the budget."""
    llm = make_llm(
        {
            "summarizer": [json.dumps({"executive_summary": "tiny", "one_line_takeaway": "t"})],
            "insights": [json.dumps({"takeaways": ["More research is needed."]})],
        }
    )
    result = run(settings, llm, document)

    assert result.status in {"completed", "completed_with_warnings"}
    assert report_for(result.brief, "summary").attempts == 3
    assert report_for(result.brief, "insights").attempts == 3


# --------------------------------------------------------------------------
# Failure handling
# --------------------------------------------------------------------------


def test_a_dead_analyzer_aborts_the_run(settings, make_llm, document):
    """Analysis is critical: everything downstream depends on it."""
    llm = make_llm({"analyzer": ["this is not json"], "analyzer:repair": ["still not json"]})
    result = run(settings, llm, document)

    assert result.status == "failed"
    assert result.brief is not None  # a partial brief is still returned
    assert result.brief.analysis is None
    assert any("analysis" in error for error in result.brief.errors)
    assert report_for(result.brief, "analysis").attempts == 3


def test_a_dead_citation_extractor_only_degrades_the_brief(settings, make_llm, document):
    """Citations are not critical: warn, keep going, still deliver a brief."""
    llm = make_llm({"citations": ["not json"], "citations:repair": ["not json either"]})
    result = run(settings, llm, document)

    assert result.status == "completed_with_warnings"
    assert result.brief.citations is None
    assert result.brief.analysis is not None
    assert result.brief.insights is not None  # the pipeline continued past the failure


def test_metadata_failure_falls_back_to_a_guessed_title(settings, make_llm, document):
    llm = make_llm({"metadata": ["not json"], "metadata:repair": ["not json"]})
    result = run(settings, llm, document)

    assert result.ok
    assert result.brief.metadata.title  # guessed from the first line of the paper
    assert any("Metadata extraction failed" in warning for warning in result.brief.warnings)


def test_reviewer_failure_falls_back_to_deterministic_checks(settings, make_llm, document):
    """If the judge is unavailable, validators alone still gate the stage."""
    llm = make_llm({"review:analysis": ["not json"], "review:analysis:repair": ["not json"]})
    result = run(settings, llm, document)

    report = report_for(result.brief, "analysis")
    assert report.history[0].reviewer == "validator"
    assert report.approved  # validators found nothing wrong, so 7.5 >= 7.0


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


def test_insights_agent_can_be_disabled(settings, make_llm, document):
    result = run(settings.with_overrides(enable_insights=False), make_llm(), document)

    assert result.ok
    assert result.brief.insights is None
    assert {report.stage for report in result.brief.stage_reports} == {
        "analysis",
        "summary",
        "citations",
    }


def test_a_higher_threshold_rejects_a_mediocre_draft(settings, make_llm, document):
    """The same 8.0 review passes at 7.0 and fails at 9.0."""
    strict = settings.with_overrides(quality_threshold=9.0)
    result = run(strict, make_llm(), document)

    report = report_for(result.brief, "summary")
    assert report.attempts == 3
    assert report.accepted_below_threshold
