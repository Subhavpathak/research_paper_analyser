"""Research Paper Analyzer — a multi-agent system that turns a paper into a brief.

Public API::

    from rpa import Settings, Pipeline, render_markdown

    pipeline = Pipeline(Settings.from_env())
    result = pipeline.run("https://arxiv.org/abs/1706.03762")
    print(render_markdown(result.brief))
"""

from __future__ import annotations

__version__ = "1.0.0"

from .config import Settings
from .errors import RPAError
from .pipeline import Pipeline, RunResult, analyse
from .report import render_markdown, save_brief
from .schemas import ResearchBrief

__all__ = [
    "__version__",
    "Settings",
    "Pipeline",
    "RunResult",
    "analyse",
    "ResearchBrief",
    "render_markdown",
    "save_brief",
    "RPAError",
]
