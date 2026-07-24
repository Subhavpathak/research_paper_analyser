"""Paper ingestion: loading, section detection and context budgeting."""

from .context import ContextBuilder, chunk_text, estimate_tokens, truncate_middle
from .loader import PaperDocument, load_inline_text, load_paper, load_pdf_bytes
from .sections import Sections, split_references, split_sections

__all__ = [
    "PaperDocument",
    "load_paper",
    "load_inline_text",
    "load_pdf_bytes",
    "Sections",
    "split_sections",
    "split_references",
    "ContextBuilder",
    "chunk_text",
    "estimate_tokens",
    "truncate_middle",
]
