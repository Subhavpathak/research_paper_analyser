"""Getting a paper into memory as clean text.

Accepts a local PDF, a local text file, a URL (including arXiv abstract pages,
which are rewritten to the PDF endpoint), or raw text.  PDF extraction uses
``pdfplumber`` first — it preserves reading order and column layout far better
than the alternatives — and falls back to ``pypdf`` if pdfplumber chokes on a
malformed file.

The cleaner is deliberately conservative: it repairs the artefacts that
reliably break downstream parsing (hyphenation across line breaks, ligature
glyphs, page furniture repeated on every page) and leaves everything else
alone, because section detection depends on the original line structure.
"""

from __future__ import annotations

import io
import os
import re
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlparse

from ..errors import EmptyPaperError, PaperLoadError
from ..logging_utils import get_logger

MAX_DOWNLOAD_BYTES = 60 * 1024 * 1024  # 60 MB is far beyond any real paper
USER_AGENT = "research-paper-analyzer/1.0 (+https://github.com/)"

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
    "\ufeff": "",
}

_ARXIV_ABS_RE = re.compile(r"arxiv\.org/abs/(?P<id>[\w.\-/]+)", re.IGNORECASE)


@dataclass
class PaperDocument:
    """Cleaned paper text plus provenance."""

    text: str
    source: str
    source_type: str  # 'pdf' | 'text' | 'url-pdf' | 'url-text' | 'inline'
    page_count: int | None = None
    extractor: str | None = None
    truncated: bool = False

    @property
    def char_count(self) -> int:
        return len(self.text)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def load_paper(source: str, *, max_chars: int = 400_000) -> PaperDocument:
    """Load a paper from a path or URL and return cleaned text."""
    log = get_logger()
    if not source or not source.strip():
        raise PaperLoadError("No paper source was provided.")
    source = source.strip()

    if _is_url(source):
        document = _load_from_url(source)
    else:
        document = _load_from_path(source)

    document.text = clean_text(document.text)
    if not document.text or len(document.text) < 200:
        raise EmptyPaperError(
            f"Almost no text could be extracted from {source!r}. "
            "If this is a scanned PDF, run it through OCR first "
            "(e.g. `ocrmypdf in.pdf out.pdf`) or pass a .txt file instead."
        )
    if len(document.text) > max_chars:
        log.warning(
            "Paper truncated to fit the configured ceiling",
            extra={"original_chars": len(document.text), "max_chars": max_chars},
        )
        document.text = document.text[:max_chars]
        document.truncated = True

    log.info(
        "Paper loaded",
        extra={
            "source": source,
            "source_type": document.source_type,
            "pages": document.page_count,
            "chars": document.char_count,
            "extractor": document.extractor,
        },
    )
    return document


def load_inline_text(text: str, *, max_chars: int = 400_000) -> PaperDocument:
    """Wrap pasted text (used by the UI and ``--text``) as a document."""
    cleaned = clean_text(text)
    if len(cleaned) < 200:
        raise EmptyPaperError("The pasted text is too short to analyse (need ~200+ characters).")
    truncated = len(cleaned) > max_chars
    return PaperDocument(
        text=cleaned[:max_chars],
        source="pasted text",
        source_type="inline",
        extractor="none",
        truncated=truncated,
    )


def load_pdf_bytes(
    data: bytes, *, source: str = "uploaded.pdf", max_chars: int = 400_000
) -> PaperDocument:
    """Parse an in-memory PDF (used by the Streamlit uploader)."""
    document = _extract_pdf(data, source=source, source_type="pdf")
    document.text = clean_text(document.text)
    if len(document.text) < 200:
        raise EmptyPaperError(
            f"No extractable text in {source!r} — it looks like a scanned image PDF. "
            "Run OCR on it first, or paste the text directly."
        )
    if len(document.text) > max_chars:
        document.text = document.text[:max_chars]
        document.truncated = True
    return document


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def _is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"}


def normalise_url(url: str) -> str:
    """Point arXiv abstract/HTML links at the PDF so we can parse them."""
    match = _ARXIV_ABS_RE.search(url)
    if match:
        return f"https://arxiv.org/pdf/{match.group('id')}"
    return url


def _load_from_url(url: str) -> PaperDocument:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise PaperLoadError("The 'requests' package is required to fetch URLs.") from exc

    target = normalise_url(url)
    try:
        response = requests.get(
            target,
            timeout=60,
            headers={"User-Agent": USER_AGENT},
            stream=True,
            allow_redirects=True,
        )
        response.raise_for_status()
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=65536):
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                raise PaperLoadError(f"Refusing to download more than {MAX_DOWNLOAD_BYTES} bytes.")
        data = b"".join(chunks)
        content_type = response.headers.get("Content-Type", "").lower()
    except PaperLoadError:
        raise
    except Exception as exc:
        raise PaperLoadError(f"Could not download {target}: {exc}") from exc

    looks_like_pdf = data[:5] == b"%PDF-" or "pdf" in content_type or target.endswith(".pdf")
    if looks_like_pdf:
        return _extract_pdf(data, source=url, source_type="url-pdf")

    text = data.decode("utf-8", errors="replace")
    if "html" in content_type or text.lstrip()[:200].lower().startswith(("<!doctype", "<html")):
        text = _strip_html(text)
    return PaperDocument(text=text, source=url, source_type="url-text", extractor="http")


def _load_from_path(path: str) -> PaperDocument:
    if not os.path.exists(path):
        raise PaperLoadError(
            f"File not found: {path!r}. Pass a path to a PDF/TXT file, or an http(s) URL."
        )
    if os.path.isdir(path):
        raise PaperLoadError(f"{path!r} is a directory, not a paper.")

    suffix = os.path.splitext(path)[1].lower()
    try:
        if suffix == ".pdf":
            with open(path, "rb") as handle:
                return _extract_pdf(handle.read(), source=path, source_type="pdf")
        with open(path, encoding="utf-8", errors="replace") as handle:
            return PaperDocument(
                text=handle.read(), source=path, source_type="text", extractor="plain"
            )
    except PaperLoadError:
        raise
    except OSError as exc:
        raise PaperLoadError(f"Could not read {path!r}: {exc}") from exc


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------


def _extract_pdf(data: bytes, *, source: str, source_type: str) -> PaperDocument:
    """pdfplumber first, pypdf as a fallback; raise only if both fail."""
    log = get_logger()
    errors: list[str] = []

    try:
        import pdfplumber

        pages: list[str] = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text(x_tolerance=1.5, y_tolerance=3) or "")
        text = _join_pages(pages)
        if len(text.strip()) >= 200:
            return PaperDocument(
                text=text,
                source=source,
                source_type=source_type,
                page_count=len(pages),
                extractor="pdfplumber",
            )
        errors.append("pdfplumber returned almost no text")
    except Exception as exc:
        errors.append(f"pdfplumber: {exc}")
        log.debug("pdfplumber failed, trying pypdf", extra={"error": str(exc)[:300]})

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
        text = _join_pages(pages)
        if text.strip():
            return PaperDocument(
                text=text,
                source=source,
                source_type=source_type,
                page_count=len(pages),
                extractor="pypdf",
            )
        errors.append("pypdf returned no text")
    except Exception as exc:
        errors.append(f"pypdf: {exc}")

    raise PaperLoadError(f"PDF text extraction failed for {source!r} ({'; '.join(errors)}).")


def _join_pages(pages: list[str]) -> str:
    """Drop repeated page furniture, then join pages with explicit markers."""
    pages = [p or "" for p in pages]
    furniture = _repeated_lines(pages)
    cleaned: list[str] = []
    for page in pages:
        lines = [
            line
            for line in page.splitlines()
            if _normalise_line(line) not in furniture and not _is_page_number(line)
        ]
        cleaned.append("\n".join(lines).strip())
    return "\n\n".join(part for part in cleaned if part)


def _repeated_lines(pages: list[str], min_pages: int = 4, ratio: float = 0.6) -> set[str]:
    """Lines that appear near the top/bottom of most pages are headers/footers."""
    if len(pages) < min_pages:
        return set()
    counter: Counter[str] = Counter()
    for page in pages:
        lines = [line for line in page.splitlines() if line.strip()]
        edge = lines[:2] + lines[-2:]
        for line in set(_normalise_line(item) for item in edge):
            if line:
                counter[line] += 1
    threshold = max(3, int(len(pages) * ratio))
    return {line for line, count in counter.items() if count >= threshold and len(line) < 120}


def _normalise_line(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line)).strip().lower()


def _is_page_number(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and len(stripped) <= 4 and stripped.strip("()[]-. ").isdigit()


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Normalise glyphs, repair hyphenation, and collapse pathological spacing."""
    if not text:
        return ""
    for source, target in _LIGATURES.items():
        text = text.replace(source, target)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Word split across a line break: "exam-\nple" -> "example"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse runs of blank lines to at most two.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Trim trailing spaces without touching indentation-based structure.
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def _strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?is)<br\s*/?>|</p>|</div>|</h[1-6]>", "\n", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    return re.sub(r"[ \t]{2,}", " ", text)
