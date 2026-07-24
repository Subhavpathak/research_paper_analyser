"""Configuration, report rendering and the command-line entry points."""

from __future__ import annotations

import json

import pytest

from rpa.cli import main
from rpa.config import DEFAULT_MODELS, Settings
from rpa.ingest.loader import load_inline_text
from rpa.pipeline import Pipeline
from rpa.report import render_markdown, save_brief, slugify
from rpa.samples import SAMPLE_PAPER_TEXT


@pytest.fixture
def brief(settings, make_llm):
    document = load_inline_text(SAMPLE_PAPER_TEXT)
    pipeline = Pipeline(settings, llm=make_llm(), configure_logging=False, run_id="report")
    return pipeline.run(document=document).brief


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


def test_missing_api_key_is_reported_clearly():
    settings = Settings(provider="anthropic", model="claude-haiku-4-5", api_key="")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        settings.validate()


def test_mock_provider_needs_no_key():
    Settings(provider="mock", model="mock-1").validate()  # does not raise


def test_switching_provider_switches_the_default_model():
    settings = Settings(provider="anthropic", model=DEFAULT_MODELS["anthropic"])
    assert settings.with_overrides(provider="openai").model == DEFAULT_MODELS["openai"]


def test_an_explicit_model_survives_a_provider_switch():
    settings = Settings(provider="anthropic", model="my-custom-model")
    assert settings.with_overrides(provider="openai").model == "my-custom-model"


def test_none_overrides_are_ignored():
    settings = Settings(provider="mock", quality_threshold=8.0)
    assert settings.with_overrides(quality_threshold=None).quality_threshold == 8.0


def test_impossible_threshold_is_rejected():
    with pytest.raises(ValueError):
        Settings(provider="mock", quality_threshold=42).validate()


# --------------------------------------------------------------------------
# Report rendering
# --------------------------------------------------------------------------


def test_markdown_contains_every_required_section(brief):
    markdown = render_markdown(brief)
    for heading in (
        "## 1. Paper metadata",
        "## 2. Executive summary",
        "## 3. Research analysis",
        "## 4. Citations and references",
        "## 5. Key insights",
        "## Appendix — quality control",
    ):
        assert heading in markdown


def test_markdown_reports_the_audit_trail(brief):
    markdown = render_markdown(brief)
    assert "Iteration history" in markdown
    assert "Quality threshold" in markdown
    assert "Attempt 1:" in markdown


def test_appendix_can_be_omitted(brief):
    assert "Appendix" not in render_markdown(brief, include_appendix=False)


def test_table_cells_are_escaped():
    from rpa.report import _escape_cell

    assert _escape_cell("a | b\nc") == "a \\| b c"


def test_json_export_round_trips(brief):
    payload = json.loads(brief.to_json())
    assert payload["metadata"]["title"]
    assert len(payload["citations"]["citations"]) == 12
    assert payload["stats"]["llm_calls"] == 9


def test_save_brief_writes_the_requested_formats(brief, tmp_path):
    written = save_brief(brief, str(tmp_path), formats=("md",))
    assert set(written) == {"md"}
    assert (tmp_path / written["md"].split("/")[-1]).exists()

    both = save_brief(brief, str(tmp_path))
    assert set(both) == {"md", "json"}


def test_slugify_produces_a_safe_filename():
    assert slugify("Adaptive Token Pruning: A Study!") == "adaptive-token-pruning-a-study"
    assert slugify("") == ""


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_selftest_command_passes(capsys):
    assert main(["selftest"]) == 0
    assert "selftest PASSED" in capsys.readouterr().out


def test_version_command(capsys):
    assert main(["version"]) == 0
    assert "research-paper-analyzer" in capsys.readouterr().out


def test_analyze_command_writes_a_brief(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    paper = tmp_path / "paper.txt"
    paper.write_text(SAMPLE_PAPER_TEXT, encoding="utf-8")

    exit_code = main(
        [
            "analyze",
            str(paper),
            "--provider",
            "mock",
            "--out",
            str(tmp_path / "out"),
            "--quiet",
        ]
    )

    assert exit_code == 0
    written = list((tmp_path / "out").glob("*.md"))
    assert written and "Executive summary" in written[0].read_text(encoding="utf-8")


def test_analyze_requires_a_source(capsys):
    assert main(["analyze", "--provider", "mock"]) == 2
    assert "provide a paper source" in capsys.readouterr().err
