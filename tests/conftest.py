"""Shared fixtures.

Every test runs against the offline :class:`MockLLM`, so the suite is fast,
deterministic and free — and it still exercises the real graph, the real
validators and the real report renderer.
"""

from __future__ import annotations

import pytest

from rpa.config import Settings
from rpa.ingest.sections import split_sections
from rpa.llm.providers import MockLLM
from rpa.samples import SAMPLE_PAPER_TEXT


@pytest.fixture(scope="session")
def sample_text() -> str:
    return SAMPLE_PAPER_TEXT


@pytest.fixture(scope="session")
def sections(sample_text: str):
    return split_sections(sample_text)


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Mock-provider settings that keep all artefacts inside tmp_path."""
    return Settings(
        provider="mock",
        model="mock-1",
        quality_threshold=7.0,
        max_retries=2,
        output_dir=str(tmp_path / "output"),
        log_dir=str(tmp_path / "logs"),
        log_level="WARNING",
    )


@pytest.fixture
def make_llm():
    """Build a MockLLM with an optional per-tag script override."""

    def _factory(script: dict[str, list[str]] | None = None) -> MockLLM:
        return MockLLM(script=script or {}, model="mock-1", requests_per_minute=100000)

    return _factory
