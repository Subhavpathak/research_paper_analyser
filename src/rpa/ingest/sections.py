"""Section detection.

Agents do much better when they are handed the *right part* of a paper: the
citation extractor wants the reference list, the analyzer wants method and
results, the summariser wants abstract plus conclusion.  This module turns raw
paper text into named blocks so the context builder can make that choice.

The detector is heuristic by necessity — there is no universal heading format
across arXiv, IEEE and journal PDFs — so it is written defensively: anything it
cannot classify stays available as ``body``, and every downstream consumer has
a fallback path for papers with no detectable structure at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

#: Canonical section name -> regex fragments that identify its heading.
CANONICAL_PATTERNS: dict[str, str] = {
    "abstract": r"abstract",
    "introduction": r"introduction|motivation",
    "related_work": r"related\s+work|prior\s+work|literature\s+review|background\s+and\s+related",
    "background": r"background|preliminaries|problem\s+(formulation|setting|statement)",
    "method": r"method(s|ology)?|approach|model|architecture|proposed|framework|system\s+design|our\s+\w+",
    "experiments": r"experiment(s|al)?(\s+(setup|design|protocol))?|evaluation|study\s+design|implementation\s+details|datasets?",
    "results": r"results?|findings|analysis|ablation|performance",
    "discussion": r"discussion|limitations?|threats\s+to\s+validity|future\s+work",
    "conclusion": r"conclusion(s)?|concluding\s+remarks|summary",
    "acknowledgements": r"acknowledge?ments?|funding|author\s+contributions",
    "references": r"references|bibliography|works\s+cited|literature\s+cited",
    "appendix": r"appendix|supplementary|supplemental",
}

_NUMBER_PREFIX = r"(?:(?:\d{1,2}|[IVXLC]{1,6}|[A-Z])(?:\.\d{1,2})*[.)]?\s+)?"
_HEADING_MAX_LEN = 90

_CANONICAL_HEADING_RE = re.compile(
    r"^\s*" + _NUMBER_PREFIX + r"(" + "|".join(CANONICAL_PATTERNS.values()) + r")\s*[:.]?\s*$",
    re.IGNORECASE,
)
_NUMBERED_HEADING_RE = re.compile(r"^\s*(?:\d{1,2})(?:\.\d{1,2})*[.)]?\s+[A-Z][^.!?]{2,80}$")
_ALLCAPS_HEADING_RE = re.compile(r"^\s*[A-Z][A-Z0-9 \-:&/,']{3,60}$")


@dataclass
class Sections:
    """Named blocks of a paper, plus the raw text they came from."""

    raw: str
    blocks: list[tuple[str, str]] = field(default_factory=list)  # (heading, body)
    canonical: dict[str, str] = field(default_factory=dict)  # canonical name -> text

    # -- access helpers ---------------------------------------------------
    def get(self, *names: str, default: str = "") -> str:
        """First non-empty canonical section among ``names``."""
        for name in names:
            text = self.canonical.get(name, "").strip()
            if text:
                return text
        return default

    def join(self, *names: str, separator: str = "\n\n") -> str:
        """Concatenate the named sections that exist, in the order given."""
        parts = [
            f"## {name.replace('_', ' ').title()}\n{self.canonical[name].strip()}"
            for name in names
            if self.canonical.get(name, "").strip()
        ]
        return separator.join(parts)

    @property
    def references(self) -> str:
        return self.canonical.get("references", "").strip()

    @property
    def front_matter(self) -> str:
        """Title block + abstract: everything before the first real section."""
        head = self.canonical.get("_front", "").strip()
        abstract = self.canonical.get("abstract", "").strip()
        return (head + "\n\n" + abstract).strip() if abstract else head

    @property
    def detected(self) -> list[str]:
        return [name for name in self.canonical if not name.startswith("_")]

    @property
    def has_structure(self) -> bool:
        return len(self.detected) >= 2


# ---------------------------------------------------------------------------


def split_sections(text: str) -> Sections:
    """Split ``text`` into headed blocks and map them to canonical names."""
    sections = Sections(raw=text)
    if not text.strip():
        return sections

    lines = text.split("\n")
    heading_indices: list[int] = [
        index for index, line in enumerate(lines) if _is_heading(line, lines, index)
    ]

    if not heading_indices:
        sections.canonical["_front"] = text[:4000]
        sections.canonical["body"] = text
        sections.blocks = [("body", text)]
        return sections

    front = "\n".join(lines[: heading_indices[0]]).strip()
    if front:
        sections.canonical["_front"] = front
        sections.blocks.append(("_front", front))

    bounds = heading_indices + [len(lines)]
    for position, start in enumerate(heading_indices):
        heading = lines[start].strip()
        body = "\n".join(lines[start + 1 : bounds[position + 1]]).strip()
        if not body:
            continue
        sections.blocks.append((heading, body))
        name = canonical_name(heading)
        if name:
            # Papers repeat headings (e.g. per-experiment "Results"); keep them all.
            existing = sections.canonical.get(name, "")
            sections.canonical[name] = f"{existing}\n\n{body}".strip() if existing else body

    if "body" not in sections.canonical:
        sections.canonical["body"] = text
    return sections


def canonical_name(heading: str) -> str | None:
    """Map a heading line onto a canonical section name, if it matches one."""
    cleaned = heading.strip().strip("#").strip()
    if len(cleaned) > _HEADING_MAX_LEN:
        return None
    stripped = re.sub(r"^" + _NUMBER_PREFIX, "", cleaned, flags=re.IGNORECASE).strip(" .:")
    for name, pattern in CANONICAL_PATTERNS.items():
        if re.fullmatch(pattern, stripped, flags=re.IGNORECASE):
            return name
    for name, pattern in CANONICAL_PATTERNS.items():
        if re.match(r"^(" + pattern + r")\b", stripped, flags=re.IGNORECASE):
            return name
    return None


def _is_heading(line: str, lines: list[str], index: int) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > _HEADING_MAX_LEN:
        return False
    if stripped.endswith((".", ",", ";")) and not _CANONICAL_HEADING_RE.match(stripped):
        return False
    if _CANONICAL_HEADING_RE.match(stripped):
        return True
    # Structural headings need whitespace above them to avoid matching the
    # first line of a paragraph or an entry inside the reference list.
    previous_blank = index == 0 or not lines[index - 1].strip()
    if not previous_blank:
        return False
    if _NUMBERED_HEADING_RE.match(stripped):
        return True
    if _ALLCAPS_HEADING_RE.match(stripped) and len(stripped.split()) <= 8:
        return True
    return False


def split_references(references_text: str) -> list[str]:
    """Split a reference block into individual entries.

    Handles the three common layouts: ``[1] ...``, ``1. ...`` and hanging-indent
    entries that simply start with an author surname.
    """
    text = references_text.strip()
    if not text:
        return []

    bracketed = re.split(r"\n?\s*\[\s*\d{1,3}\s*\]\s*", text)
    if len(bracketed) > 3:
        return [_tidy(entry) for entry in bracketed if _tidy(entry)]

    numbered = re.split(r"\n\s*\d{1,3}[.)]\s+", "\n" + text)
    if len(numbered) > 3:
        return [_tidy(entry) for entry in numbered if _tidy(entry)]

    paragraphs = re.split(r"\n{2,}", text)
    if len(paragraphs) > 3:
        return [_tidy(entry) for entry in paragraphs if _tidy(entry)]

    # Last resort: a new entry starts on a line beginning with a capitalised
    # surname followed by initials or a year.
    entries = re.split(r"\n(?=[A-Z][A-Za-z'\-]+,?\s+(?:[A-Z]\.|and\b|\(\d{4}\)))", text)
    return [_tidy(entry) for entry in entries if _tidy(entry)]


def _tidy(entry: str) -> str:
    return re.sub(r"\s+", " ", entry).strip(" .;,\n\t")
