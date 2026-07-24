"""Ingestion: JSON recovery, section detection, reference splitting, budgeting."""

from __future__ import annotations

import pytest

from rpa.ingest.context import ContextBuilder, chunk_text, estimate_tokens, truncate_middle
from rpa.ingest.loader import clean_text, load_inline_text, normalise_url
from rpa.ingest.sections import canonical_name, split_references, split_sections
from rpa.llm.json_utils import extract_json_object, loads_lenient

# --------------------------------------------------------------------------
# JSON recovery
# --------------------------------------------------------------------------


def test_parses_plain_json():
    assert loads_lenient('{"a": 1}') == {"a": 1}


def test_strips_code_fences_and_preamble():
    raw = 'Sure! Here you go:\n```json\n{"score": 8.5}\n```\nHope that helps.'
    assert loads_lenient(raw) == {"score": 8.5}


def test_repairs_trailing_comma():
    assert loads_lenient('{"a": 1, "b": [1, 2,],}') == {"a": 1, "b": [1, 2]}


def test_repairs_raw_newline_inside_string():
    assert loads_lenient('{"text": "line one\nline two"}')["text"] == "line one\nline two"


def test_ignores_braces_inside_strings():
    assert loads_lenient('{"a": "not } the end", "b": 2}')["b"] == 2


def test_raises_when_no_object_present():
    with pytest.raises(ValueError):
        loads_lenient("there is no json here")


def test_extract_returns_none_without_object():
    assert extract_json_object("plain text") is None


# --------------------------------------------------------------------------
# Cleaning and loading
# --------------------------------------------------------------------------


def test_clean_text_repairs_hyphenation_and_ligatures():
    assert clean_text("effi\ufb01cient exam-\nple") == "effificient example"


def test_arxiv_abs_url_is_rewritten_to_pdf():
    assert normalise_url("https://arxiv.org/abs/1706.03762") == "https://arxiv.org/pdf/1706.03762"
    assert normalise_url("https://example.org/paper.pdf") == "https://example.org/paper.pdf"


def test_inline_text_rejects_tiny_input():
    from rpa.errors import EmptyPaperError

    with pytest.raises(EmptyPaperError):
        load_inline_text("too short")


# --------------------------------------------------------------------------
# Section detection
# --------------------------------------------------------------------------


def test_detects_the_expected_sections(sections):
    for name in ("abstract", "introduction", "method", "results", "references", "conclusion"):
        assert name in sections.canonical, f"missing section: {name}"
    assert sections.has_structure


def test_front_matter_contains_title_and_authors(sections):
    assert "Adaptive Token Pruning" in sections.front_matter


def test_canonical_name_handles_numbering_and_case():
    assert canonical_name("5 Results") == "results"
    assert canonical_name("REFERENCES") == "references"
    assert canonical_name("3.1 Method") == "method"
    assert canonical_name("A wandering sentence about results in the paper") is None


def test_reference_splitting_finds_every_entry(sections):
    entries = split_references(sections.references)
    assert len(entries) == 12
    assert entries[0].startswith("Vaswani")


def test_unstructured_text_falls_back_to_body():
    plain = split_sections("just one long paragraph " * 60)
    assert not plain.has_structure
    assert plain.canonical["body"]


# --------------------------------------------------------------------------
# Context budgeting
# --------------------------------------------------------------------------


def test_truncate_middle_keeps_both_ends():
    text = "START" + ("x" * 5000) + "END"
    trimmed = truncate_middle(text, 1000)
    assert trimmed.startswith("START")
    assert trimmed.endswith("END")
    assert len(trimmed) <= 1000


def test_chunking_respects_the_limit():
    text = "\n\n".join(f"paragraph number {index} " * 20 for index in range(40))
    chunks = chunk_text(text, 1000)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)


def test_estimate_tokens_is_monotonic():
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("") == 0


def test_citation_context_uses_the_reference_block(sections):
    builder = ContextBuilder(llm=None, token_budget=8000)
    context = builder.for_citations(sections)
    assert "Vaswani" in context
    assert "Longformer" in context


def test_analysis_context_drops_the_reference_list(sections):
    builder = ContextBuilder(llm=None, token_budget=8000)
    context = builder.for_analysis(sections)
    assert "Adaptive Token Pruning" in context
    assert "ACM Computing Surveys" not in context


def test_oversized_context_is_truncated_without_an_llm(sections):
    builder = ContextBuilder(llm=None, token_budget=100)
    context = builder.for_analysis(sections)
    assert len(context) <= 100 * 4
