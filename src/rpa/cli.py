"""Command-line interface.

::

    rpa analyze paper.pdf
    rpa analyze https://arxiv.org/abs/1706.03762 --provider openai
    rpa analyze notes.txt --threshold 8 --max-retries 3 --out output/
    rpa selftest                      # offline end-to-end check, no API key

Exit codes: ``0`` success, ``1`` completed with warnings, ``2`` failure.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .config import DEFAULT_MODELS, Settings
from .errors import RPAError
from .ingest.loader import load_inline_text
from .logging_utils import setup_logging
from .pipeline import Pipeline
from .report import render_markdown, save_brief
from .state import GraphState

BANNER = "Research Paper Analyzer — multi-agent brief generator"


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rpa", description=BANNER)
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Analyse a paper and write a research brief.")
    analyze.add_argument(
        "source",
        nargs="?",
        help="Path to a PDF/TXT file, or an http(s) URL (arXiv abstract links are accepted).",
    )
    analyze.add_argument("--text", help="Analyse this raw text instead of a file or URL.")
    analyze.add_argument(
        "--provider",
        choices=sorted(DEFAULT_MODELS),
        help="LLM provider (default: from LLM_PROVIDER, else anthropic).",
    )
    analyze.add_argument("--model", help="Model name override.")
    analyze.add_argument("--threshold", type=float, help="Approval score, 1-10 (default 7).")
    analyze.add_argument("--max-retries", type=int, help="Retries per agent (default 2).")
    analyze.add_argument(
        "--no-insights", action="store_true", help="Skip the bonus Key Insights agent."
    )
    analyze.add_argument(
        "--strict",
        action="store_true",
        help="Fail the stage instead of accepting a below-threshold draft.",
    )
    analyze.add_argument("--out", help="Output directory (default: output/).")
    analyze.add_argument(
        "--format",
        choices=["md", "json", "both"],
        default="both",
        help="Which artefacts to write (default: both).",
    )
    analyze.add_argument("--print", action="store_true", help="Print the brief to stdout.")
    analyze.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    analyze.add_argument("--quiet", action="store_true", help="Suppress progress output.")

    subparsers.add_parser(
        "selftest", help="Run the whole workflow offline with the mock provider."
    )
    subparsers.add_parser("version", help="Print the version and exit.")
    return parser


# ---------------------------------------------------------------------------


def _settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    return settings.with_overrides(
        provider=getattr(args, "provider", None),
        model=getattr(args, "model", None),
        quality_threshold=getattr(args, "threshold", None),
        max_retries=getattr(args, "max_retries", None),
        enable_insights=False if getattr(args, "no_insights", False) else None,
        accept_best_effort=False if getattr(args, "strict", False) else None,
        output_dir=getattr(args, "out", None),
        log_level=getattr(args, "log_level", None),
    )


def _progress_printer(quiet: bool):
    """Print each node transition once, as the graph streams state back."""
    seen: set[str] = set()

    def on_state(state: GraphState) -> None:
        if quiet:
            return
        for item in state.get("events", []) or []:
            key = f"{item.get('stage')}:{item.get('kind')}:{item.get('attempt', '')}"
            if key in seen:
                continue
            seen.add(key)
            _print_event(item)

    return on_state


def _print_event(item: dict[str, Any]) -> None:
    stage = str(item.get("stage", "?"))
    kind = str(item.get("kind", ""))
    if kind == "review":
        verdict = item.get("verdict")
        mark = "PASS" if verdict == "approve" else "REVISE"
        print(f"  [review] {stage:<10} attempt {item.get('attempt')} → {item.get('score')}/10  {mark}")
        for issue in item.get("issues", [])[:2]:
            print(f"           · {issue}")
    elif kind == "draft":
        print(f"  [agent]  {stage:<10} draft {item.get('attempt')} ready ({item.get('seconds')}s)")
    elif kind == "error":
        print(f"  [error]  {stage:<10} {item.get('error')}")
    elif kind == "completed" and stage == "ingest":
        pages = item.get("pages")
        page_part = f", {pages} pages" if pages else ""
        found = ", ".join(item.get("sections", [])[:6]) or "none detected"
        print(f"  [input]  loaded {item.get('chars')} chars{page_part} · sections: {found}")
    elif kind == "completed" and stage == "metadata":
        print(f"  [input]  title: {item.get('title')}")
    elif kind == "aborted":
        print(f"  [abort]  run aborted at {item.get('failed_at')}")


# ---------------------------------------------------------------------------


def command_analyze(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    document = None

    if args.text:
        document = load_inline_text(args.text, max_chars=settings.max_paper_chars)
    elif not args.source:
        print("error: provide a paper source (path or URL), or use --text.", file=sys.stderr)
        return 2

    if not args.quiet:
        print(f"\n{BANNER}")
        print(f"provider={settings.provider} model={settings.model} "
              f"threshold={settings.quality_threshold} retries={settings.max_retries}\n")

    pipeline = Pipeline(settings)
    result = pipeline.run(
        args.source, document=document, on_state=_progress_printer(args.quiet)
    )

    if result.brief is None:
        print("\nRun failed before a brief could be assembled. See the log for details.",
              file=sys.stderr)
        return 2

    formats = ("md", "json") if args.format == "both" else (args.format,)
    written = save_brief(result.brief, settings.output_dir, formats=formats)

    if args.print:
        print("\n" + render_markdown(result.brief))

    if not args.quiet:
        _print_run_summary(result, written)

    return 0 if result.status == "completed" else (1 if result.ok else 2)


def _print_run_summary(result, written: dict[str, str]) -> None:
    brief = result.brief
    stats = brief.stats
    print("\n" + "-" * 62)
    print(f"status        : {result.status}")
    print(f"paper         : {brief.metadata.title}")
    for report in brief.stage_reports:
        score = f"{report.final_score:.1f}" if report.final_score is not None else "—"
        flag = " (below threshold)" if report.accepted_below_threshold else ""
        print(f"  {report.stage:<10}: {score}/10 after {report.attempts} attempt(s){flag}")
    if stats:
        cost = f"${stats.estimated_cost_usd:.4f}" if stats.estimated_cost_usd is not None else "n/a"
        print(f"llm calls     : {stats.llm_calls}  tokens in/out: "
              f"{stats.input_tokens}/{stats.output_tokens}  est. cost: {cost}")
        print(f"duration      : {stats.duration_seconds}s")
    for path in written.values():
        print(f"written       : {path}")
    if brief.warnings:
        print(f"warnings      : {len(brief.warnings)} (see the brief's appendix)")
    print("-" * 62)


def command_selftest(_: argparse.Namespace) -> int:
    """Exercise the full graph offline so a reviewer can verify it in seconds."""
    from .samples import SAMPLE_PAPER_TEXT

    settings = Settings.from_env().with_overrides(
        provider="mock", model="mock-1", log_level="WARNING"
    )
    setup_logging("WARNING", settings.log_dir, "selftest")
    document = load_inline_text(SAMPLE_PAPER_TEXT)
    pipeline = Pipeline(settings, configure_logging=False, run_id="selftest")
    result = pipeline.run(document=document)

    if not result.ok or result.brief is None:
        print("selftest FAILED — the graph did not complete.", file=sys.stderr)
        return 2

    brief = result.brief
    checks = [
        ("brief assembled", brief is not None),
        ("metadata extracted", bool(brief.metadata.title)),
        ("analysis present", brief.analysis is not None),
        ("summary present", brief.summary is not None),
        ("citations present", brief.citations is not None),
        ("insights present", brief.insights is not None),
        ("reviews recorded", all(report.history for report in brief.stage_reports)),
        ("markdown renders", len(render_markdown(brief)) > 500),
    ]
    width = max(len(name) for name, _ in checks)
    for name, passed in checks:
        print(f"  {name.ljust(width)} : {'ok' if passed else 'FAILED'}")
    failed = [name for name, passed in checks if not passed]
    print("\nselftest " + ("PASSED" if not failed else f"FAILED ({', '.join(failed)})"))
    return 0 if not failed else 2


def command_version(_: argparse.Namespace) -> int:
    from . import __version__

    print(f"research-paper-analyzer {__version__}")
    return 0


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "analyze": command_analyze,
        "selftest": command_selftest,
        "version": command_version,
    }
    try:
        return handlers[args.command](args)
    except RPAError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        print("\ninterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
