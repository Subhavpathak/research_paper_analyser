"""The agent team: one orchestrator, four specialists, one reviewer."""

from .base import SubAgent
from .boss import BossAgent, Decision
from .reviewer import ReviewAgent, validate
from .specialists import (
    CitationExtractorAgent,
    KeyInsightsAgent,
    MetadataExtractor,
    PaperAnalyzerAgent,
    SummaryGeneratorAgent,
)

__all__ = [
    "SubAgent",
    "BossAgent",
    "Decision",
    "ReviewAgent",
    "validate",
    "PaperAnalyzerAgent",
    "SummaryGeneratorAgent",
    "CitationExtractorAgent",
    "KeyInsightsAgent",
    "MetadataExtractor",
]
