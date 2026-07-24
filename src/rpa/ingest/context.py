"""Context engineering.

Research papers routinely exceed a comfortable prompt size, and stuffing 40
pages into every agent is both expensive and counter-productive — recall drops
in the middle of long contexts.  So each agent gets a *purpose-built* view of
the paper:

===================  ======================================================
Agent                Context it receives
===================  ======================================================
Metadata             first page only
Paper Analyzer       front matter + method/experiments/results/conclusion
Summary Generator    abstract + conclusion + the approved analysis
Citation Extractor   the reference list (plus in-text citation contexts)
Key Insights         analysis + summary + limitations (no raw paper needed)
Review Agent         the draft under review + a grounding excerpt
===================  ======================================================

When the selected sections still exceed the budget, the text is condensed
map-reduce style: chunk, condense each chunk with the LLM, concatenate, repeat
if necessary.  Truncation is the last resort, and it always keeps the head and
the tail (where methods and conclusions live) rather than a blind prefix.
"""

from __future__ import annotations

import re

from ..llm.base import BaseLLM
from ..logging_utils import get_logger
from .sections import Sections

CHARS_PER_TOKEN = 4  # good enough for budgeting; avoids a tokenizer dependency

_CONDENSE_SYSTEM = (
    "You compress scientific text. Preserve claims, numbers, dataset names, "
    "method details and result values exactly. Drop prose, examples and "
    "repetition. Never invent anything. Reply with JSON: "
    '{"summary": "<condensed text>"}'
)


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token)."""
    return max(0, len(text) // CHARS_PER_TOKEN)


def budget_chars(tokens: int) -> int:
    return tokens * CHARS_PER_TOKEN


def truncate_middle(text: str, max_chars: int, marker: str = "\n\n[... trimmed ...]\n\n") -> str:
    """Keep the beginning and the end of ``text``, drop the middle."""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(marker) + 200:
        return text[:max_chars]
    keep = max_chars - len(marker)
    head = int(keep * 0.65)
    tail = keep - head
    return text[:head] + marker + text[-tail:]


class ContextBuilder:
    """Builds the per-agent views described in the module docstring."""

    def __init__(
        self,
        llm: BaseLLM | None = None,
        *,
        token_budget: int = 12000,
        condense_chunk_tokens: int = 6000,
    ) -> None:
        self.llm = llm
        self.token_budget = token_budget
        self.condense_chunk_tokens = condense_chunk_tokens
        self._log = get_logger()

    # -- per-agent views ---------------------------------------------------

    def for_metadata(self, sections: Sections) -> str:
        head = sections.front_matter or sections.raw[:4000]
        return truncate_middle(head, budget_chars(1500))

    def for_analysis(self, sections: Sections) -> str:
        if sections.has_structure:
            selected = sections.join(
                "abstract",
                "introduction",
                "background",
                "method",
                "experiments",
                "results",
                "discussion",
                "conclusion",
            )
            if not selected.strip():
                selected = sections.canonical.get("body", sections.raw)
        else:
            selected = sections.canonical.get("body", sections.raw)
        selected = self._drop_references(selected, sections)
        return self.fit(selected, self.token_budget, label="analysis")

    def for_summary(self, sections: Sections, analysis_json: str) -> str:
        paper_part = sections.join("abstract", "introduction", "conclusion") or truncate_middle(
            sections.raw, budget_chars(3000)
        )
        paper_part = self.fit(paper_part, int(self.token_budget * 0.5), label="summary")
        return (
            "APPROVED ANALYSIS (already reviewed, treat as ground truth):\n"
            f"{analysis_json}\n\n"
            "PAPER EXCERPTS:\n"
            f"{paper_part}"
        )

    def for_citations(self, sections: Sections) -> str:
        references = sections.references
        if not references:
            # No detectable reference heading: fall back to the tail of the
            # paper, which is where the list almost always sits.
            references = sections.raw[-int(budget_chars(self.token_budget) * 0.8) :]
            self._log.warning("No 'References' heading found; using the tail of the paper.")
        contexts = self._citation_contexts(sections.raw)
        block = self.fit(references, int(self.token_budget * 0.8), label="citations")
        if contexts:
            block += "\n\nIN-TEXT CITATION CONTEXTS (for judging which works are key):\n" + contexts
        return block

    def for_insights(self, analysis_json: str, summary_text: str, sections: Sections) -> str:
        limitations = sections.get("discussion", "conclusion")[:3000]
        return (
            f"APPROVED ANALYSIS:\n{analysis_json}\n\n"
            f"APPROVED SUMMARY:\n{summary_text}\n\n"
            f"DISCUSSION / LIMITATIONS EXCERPT:\n{limitations}"
        )

    def grounding_excerpt(self, sections: Sections, stage: str, tokens: int = 3500) -> str:
        """A slice of the *source* paper the reviewer checks the draft against."""
        if stage == "citations":
            text = sections.references or sections.raw[-budget_chars(tokens) :]
        elif stage == "summary":
            text = sections.join("abstract", "conclusion") or sections.raw[: budget_chars(tokens)]
        else:
            text = (
                sections.join("abstract", "method", "results", "conclusion")
                or sections.raw
            )
        return truncate_middle(text, budget_chars(tokens))

    # -- budgeting ---------------------------------------------------------

    def fit(self, text: str, token_budget: int, *, label: str = "context") -> str:
        """Return ``text`` shrunk to ``token_budget``, condensing when possible."""
        limit = budget_chars(token_budget)
        if len(text) <= limit:
            return text

        if self.llm is not None:
            self._log.info(
                "Context over budget, condensing",
                extra={"label": label, "chars": len(text), "limit": limit},
            )
            condensed = self._map_reduce(text, token_budget, label=label)
            if condensed and len(condensed) <= limit:
                return condensed
            text = condensed or text

        self._log.warning(
            "Falling back to truncation", extra={"label": label, "chars": len(text)}
        )
        return truncate_middle(text, limit)

    def _map_reduce(self, text: str, token_budget: int, *, label: str, depth: int = 0) -> str:
        """Condense chunk by chunk until the text fits (max two passes)."""
        from ..llm.json_utils import loads_lenient

        if depth > 1 or self.llm is None:
            return text

        chunks = chunk_text(text, budget_chars(self.condense_chunk_tokens))
        target_per_chunk = max(200, (budget_chars(token_budget) // max(1, len(chunks))) - 100)
        pieces: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            prompt = (
                f"Condense the following excerpt to at most {target_per_chunk // 5} words. "
                "Keep every claim, number and name.\n\n"
                f"EXCERPT {index}/{len(chunks)}:\n{chunk}"
            )
            try:
                response = self.llm.complete(_CONDENSE_SYSTEM, prompt, tag="condense")
                pieces.append(str(loads_lenient(response.text).get("summary", "")).strip())
            except Exception as exc:  # condensation is best-effort
                self._log.warning(
                    "Condensation failed for a chunk; truncating it instead",
                    extra={"label": label, "chunk": index, "error": str(exc)[:200]},
                )
                pieces.append(chunk[:target_per_chunk])

        merged = "\n\n".join(piece for piece in pieces if piece)
        if len(merged) > budget_chars(token_budget):
            return self._map_reduce(merged, token_budget, label=label, depth=depth + 1)
        return merged

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _drop_references(text: str, sections: Sections) -> str:
        """The analyzer does not need 60 reference entries eating its budget."""
        references = sections.references
        if references and references in text:
            return text.replace(references, "[reference list omitted]")
        return text

    @staticmethod
    def _citation_contexts(text: str, limit: int = 40) -> str:
        """Sentences containing in-text citation markers, e.g. '[12]' or '(Smith, 2019)'."""
        pattern = re.compile(r"[^.\n]{0,160}(?:\[\d{1,3}(?:[,–-]\s*\d{1,3})*\]|\([A-Z][A-Za-z]+(?: et al\.)?,? \d{4}\))[^.\n]{0,160}\.")
        matches = [re.sub(r"\s+", " ", match.group(0)).strip() for match in pattern.finditer(text)]
        seen: set[str] = set()
        unique: list[str] = []
        for match in matches:
            if match not in seen:
                seen.add(match)
                unique.append(match)
            if len(unique) >= limit:
                break
        return "\n".join(f"- {item}" for item in unique)


def chunk_text(text: str, max_chars: int, overlap: int = 200) -> list[str]:
    """Split text on paragraph boundaries into chunks of at most ``max_chars``."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        if len(paragraph) <= max_chars:
            current = paragraph
            continue
        # A single monster paragraph: hard-split it with a little overlap.
        start = 0
        while start < len(paragraph):
            chunks.append(paragraph[start : start + max_chars])
            start += max_chars - overlap
        current = ""
    if current:
        chunks.append(current)
    return chunks
