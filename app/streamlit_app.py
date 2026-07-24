"""Streamlit front-end.

Run it with::

    streamlit run app/streamlit_app.py

The interface is built around one idea: a research brief is only as trustworthy
as the review that produced it, so the review is not hidden in a log — it is the
main visual element. Each stage appears in a *review ledger* on the left, and
every attempt is written into that ledger as it happens, including the attempts
that were rejected. You can watch the Summary Generator score 5.0, get sent
back, and come back at 8.4.

Design notes: the palette is a lab-notebook one (ink navy, rule grey, a red
pen mark for rejections, a marking green for approvals); Newsreader carries the
headings, IBM Plex Sans the body and IBM Plex Mono every number, because scores
should line up in a column the way marks do on a marking sheet.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Make ``src`` importable when the app is launched from the repository root.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rpa.config import API_KEY_ENV, DEFAULT_MODELS, Settings  # noqa: E402
from rpa.errors import PaperLoadError, RPAError  # noqa: E402
from rpa.graph import NODE_LABELS  # noqa: E402
from rpa.ingest.loader import load_inline_text, load_pdf_bytes  # noqa: E402
from rpa.pipeline import Pipeline, RunResult  # noqa: E402
from rpa.report import render_markdown, slugify  # noqa: E402
from rpa.samples import SAMPLE_PAPER_TEXT  # noqa: E402
from rpa.state import STAGES  # noqa: E402

STAGE_TITLES = {
    "analysis": "Paper Analyzer",
    "summary": "Summary Generator",
    "citations": "Citation Extractor",
    "insights": "Key Insights",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,600&family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --ink:      #10203a;
  --ink-soft: #4a5a72;
  --rule:     #d3dae3;
  --wash:     #f1f4f8;
  --mark:     #b3261e;   /* the reviewer's red pen */
  --pass:     #1e6f50;
  --hold:     #b26a00;
}

html, body, [class*="css"], .stMarkdown, .stTextInput, .stSelectbox {
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
  color: var(--ink);
}
h1, h2, h3, .ledger-title {
  font-family: 'Newsreader', Georgia, serif !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em;
}
h1 { font-size: 2.4rem !important; line-height: 1.1; margin-bottom: 0.1rem !important; }

.masthead-rule { border-top: 2px solid var(--ink); margin: 0.4rem 0 0.2rem 0; }
.masthead-sub {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.14em;
  color: var(--ink-soft);
}

/* ---- review ledger ---- */
.ledger { border-left: 2px solid var(--rule); padding-left: 0.9rem; margin-top: 0.4rem; }
.ledger-row { padding: 0.45rem 0; border-bottom: 1px dotted var(--rule); }
.ledger-row:last-child { border-bottom: none; }
.ledger-stage {
  font-size: 0.95rem; font-weight: 600; display: flex; justify-content: space-between;
  align-items: baseline; gap: 0.5rem;
}
.ledger-state {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem;
  text-transform: uppercase; letter-spacing: 0.1em; color: var(--ink-soft);
}
.attempt {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem;
  display: flex; align-items: center; gap: 0.5rem; margin-top: 0.22rem;
  color: var(--ink-soft);
}
.attempt .no { min-width: 1.6rem; color: var(--ink-soft); }
.attempt.rejected .score { color: var(--mark); }
.attempt.approved .score { color: var(--pass); font-weight: 600; }
.attempt.below   .score { color: var(--hold); font-weight: 600; }

/* the marking scale: ten notches, filled to the score */
.scale { display: inline-flex; gap: 2px; }
.notch { width: 7px; height: 12px; background: var(--rule); }
.notch.on { background: var(--ink); }
.attempt.rejected .notch.on { background: var(--mark); }
.attempt.approved .notch.on { background: var(--pass); }
.attempt.below   .notch.on { background: var(--hold); }
.threshold-tick { width: 2px; height: 12px; background: var(--ink); opacity: 0.55; }

.issue { font-size: 0.76rem; color: var(--mark); margin: 0.1rem 0 0 2.1rem; }
.chip {
  display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem;
  padding: 0.12rem 0.45rem; border: 1px solid var(--rule); background: var(--wash);
  margin-right: 0.3rem;
}
blockquote { border-left: 3px solid var(--ink); background: var(--wash); padding: 0.6rem 0.9rem; }
</style>
"""


# ---------------------------------------------------------------------------
# Ledger rendering
# ---------------------------------------------------------------------------


def scale(score: float, threshold: float) -> str:
    """Ten notches filled to the score, with a tick marking the threshold."""
    filled = int(round(max(0.0, min(10.0, score))))
    tick = int(round(threshold))
    parts: list[str] = []
    for index in range(1, 11):
        if index == tick:
            parts.append('<span class="threshold-tick"></span>')
        parts.append(f'<span class="notch {"on" if index <= filled else ""}"></span>')
    return f'<span class="scale">{"".join(parts)}</span>'


def ledger_html(state: dict, settings: Settings, active_stages: list[str]) -> str:
    """The whole ledger: one block per stage, one line per attempt."""
    threshold = settings.quality_threshold
    reviews = state.get("reviews") or {}
    approved = state.get("approved") or {}
    accepted_low = state.get("accepted_below_threshold") or {}
    attempts = state.get("attempts") or {}
    current = str(state.get("current_stage", ""))

    rows: list[str] = ['<div class="ledger">']
    for stage in active_stages:
        history = reviews.get(stage, [])
        done = bool(approved.get(stage)) or bool(accepted_low.get(stage))
        if done:
            label = "accepted below threshold" if accepted_low.get(stage) else "approved"
        elif current.endswith(stage) and attempts.get(stage):
            label = "under review"
        elif attempts.get(stage):
            label = "drafting"
        else:
            label = "waiting"

        rows.append('<div class="ledger-row">')
        rows.append(
            f'<div class="ledger-stage"><span>{STAGE_TITLES[stage]}</span>'
            f'<span class="ledger-state">{label}</span></div>'
        )
        for review in history:
            last = review is history[-1]
            if review.verdict == "approve":
                css = "approved"
            elif last and accepted_low.get(stage):
                css = "below"
            else:
                css = "rejected"
            rows.append(
                f'<div class="attempt {css}"><span class="no">#{review.attempt}</span>'
                f'{scale(review.score, threshold)}'
                f'<span class="score">{review.score:.1f}</span></div>'
            )
            if css != "approved" and review.issues:
                rows.append(f'<div class="issue">{_escape(review.issues[0])}</div>')
        rows.append("</div>")
    rows.append("</div>")
    return "".join(rows)


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def sidebar() -> Settings:
    st.sidebar.markdown("### Run settings")

    provider = st.sidebar.selectbox(
        "Provider",
        ["anthropic", "openai", "gemini", "groq", "mock"],
        index=0,
        help="Pick 'mock' to walk through the whole workflow offline, with no API key.",
    )
    model = st.sidebar.text_input("Model", value=DEFAULT_MODELS[provider])

    key_env = API_KEY_ENV.get(provider, "")
    if provider != "mock":
        existing = os.getenv(key_env, "")
        entered = st.sidebar.text_input(
            f"{key_env}",
            value="",
            type="password",
            placeholder="set in .env, or paste for this session",
            help="Nothing is stored on disk. Leave blank to use the value from your environment.",
        )
        if entered:
            os.environ[key_env] = entered.strip()
        elif existing:
            st.sidebar.caption("Using the key already in your environment.")

    st.sidebar.markdown("### Quality control")
    threshold = st.sidebar.slider("Approval score", 1.0, 10.0, 7.0, 0.5)
    retries = st.sidebar.slider("Retries per agent", 0, 4, 2)
    insights = st.sidebar.toggle("Run the Key Insights agent", value=True)
    strict = st.sidebar.toggle(
        "Strict mode",
        value=False,
        help="Refuse a below-threshold draft instead of accepting the best attempt.",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "The reviewer scores every draft on accuracy, completeness, clarity and "
        "grounding. Anything under the approval score goes back to the agent that "
        "wrote it, up to the retry limit."
    )

    return Settings.from_env().with_overrides(
        provider=provider,
        model=model or DEFAULT_MODELS[provider],
        api_key=os.getenv(key_env, "") if key_env else "",
        quality_threshold=threshold,
        max_retries=retries,
        enable_insights=insights,
        accept_best_effort=not strict,
        log_level="WARNING",
    )


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def paper_input(settings: Settings):
    """Return a PaperDocument, a source string, or (None, None)."""
    upload_tab, url_tab, text_tab, sample_tab = st.tabs(
        ["Upload a PDF", "Paper URL", "Paste text", "Use the sample"]
    )

    with upload_tab:
        uploaded = st.file_uploader("PDF file", type=["pdf", "txt", "md"], label_visibility="collapsed")
        if uploaded is not None:
            data = uploaded.getvalue()
            if uploaded.name.lower().endswith(".pdf"):
                return load_pdf_bytes(data, source=uploaded.name, max_chars=settings.max_paper_chars), None
            return (
                load_inline_text(data.decode("utf-8", errors="replace"), max_chars=settings.max_paper_chars),
                None,
            )

    with url_tab:
        url = st.text_input(
            "Link to a paper",
            placeholder="https://arxiv.org/abs/1706.03762",
            label_visibility="collapsed",
        )
        if url.strip():
            return None, url.strip()

    with text_tab:
        pasted = st.text_area(
            "Paper text", height=220, placeholder="Paste the full text of a paper…",
            label_visibility="collapsed",
        )
        if pasted.strip():
            return load_inline_text(pasted, max_chars=settings.max_paper_chars), None

    with sample_tab:
        st.caption(
            "A short synthetic paper that ships with the repository. Useful for a "
            "quick end-to-end run, especially with the mock provider."
        )
        if st.checkbox("Analyse the sample paper"):
            return load_inline_text(SAMPLE_PAPER_TEXT), None

    return None, None


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def show_results(result) -> None:
    brief = result.brief
    if brief is None:
        st.error("The run ended before a brief could be assembled. Check the logs for details.")
        return

    if result.status == "completed":
        st.success("Brief complete — every stage cleared the approval score.")
    elif result.status == "completed_with_warnings":
        st.warning("Brief complete, with caveats. See *Quality control* for what to double-check.")
    else:
        st.error("The run failed. A partial brief is shown below.")

    stats = brief.stats
    if stats:
        columns = st.columns(4)
        columns[0].metric("LLM calls", stats.llm_calls)
        columns[1].metric("Tokens in / out", f"{stats.input_tokens:,} / {stats.output_tokens:,}")
        columns[2].metric(
            "Estimated cost",
            f"${stats.estimated_cost_usd:.4f}" if stats.estimated_cost_usd is not None else "n/a",
        )
        columns[3].metric("Duration", f"{stats.duration_seconds}s")

    markdown = render_markdown(brief)
    stem = slugify(brief.metadata.title) or "research-brief"

    left, right = st.columns(2)
    left.download_button("Download brief (Markdown)", markdown, f"{stem}.md", "text/markdown")
    right.download_button("Download brief (JSON)", brief.to_json(), f"{stem}.json", "application/json")

    brief_tab, analysis_tab, citations_tab, quality_tab = st.tabs(
        ["Brief", "Analysis", "Citations", "Quality control"]
    )

    with brief_tab:
        st.markdown(markdown)

    with analysis_tab:
        if brief.analysis:
            st.markdown(f"**Problem.** {brief.analysis.problem_statement}")
            st.markdown(f"**Hypothesis.** {brief.analysis.hypothesis}")
            st.markdown(f"**Methodology.** {brief.analysis.methodology}")
            if brief.analysis.experiments:
                st.markdown("**Experiments**")
                st.table(
                    [
                        {"Experiment": e.name, "Setup": e.setup, "Result": e.result}
                        for e in brief.analysis.experiments
                    ]
                )
            if brief.analysis.evidence:
                with st.expander("Evidence fragments checked against the source"):
                    for fragment in brief.analysis.evidence:
                        st.markdown(f"> {fragment}")
        else:
            st.info("No approved analysis was produced.")

    with citations_tab:
        if brief.citations and brief.citations.citations:
            st.caption(f"{brief.citations.total} references extracted · ★ marks a work the paper depends on")
            st.table(
                [
                    {
                        "★": "★" if citation.is_key else "",
                        "Reference": citation.title or citation.raw,
                        "Year": citation.year or "",
                        "Venue": citation.venue or "",
                    }
                    for citation in brief.citations.citations
                ]
            )
        else:
            st.info("No references were extracted.")

    with quality_tab:
        for report in brief.stage_reports:
            status = (
                "accepted below threshold"
                if report.accepted_below_threshold
                else ("approved" if report.approved else "not approved")
            )
            st.markdown(
                f"**{STAGE_TITLES.get(report.stage, report.stage)}** — {status} after "
                f"{report.attempts} attempt(s)"
            )
            for review in report.history:
                st.markdown(
                    f"- Attempt {review.attempt}: **{review.score}/10** ({review.verdict}) · "
                    f"accuracy {review.rubric.accuracy}, completeness {review.rubric.completeness}, "
                    f"clarity {review.rubric.clarity}, grounding {review.rubric.grounding}"
                )
                for issue in review.issues[:5]:
                    st.markdown(f"    - {issue}")
                if review.verdict == "revise" and review.feedback:
                    with st.expander(f"Feedback sent back on attempt {review.attempt}"):
                        st.write(review.feedback)
        if brief.warnings:
            st.warning("\n\n".join(f"- {warning}" for warning in brief.warnings))
        if brief.errors:
            st.error("\n\n".join(f"- {error}" for error in brief.errors))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Research Paper Analyzer", page_icon="§", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown("# Research Paper Analyzer")
    st.markdown('<div class="masthead-rule"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="masthead-sub">Boss agent · four specialists · one reviewer that '
        "sends work back</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    settings = sidebar()

    try:
        document, source = paper_input(settings)
    except (PaperLoadError, RPAError) as exc:
        st.error(str(exc))
        return

    ready = document is not None or bool(source)
    run_clicked = st.button("Generate research brief", type="primary", disabled=not ready)
    if not ready:
        st.caption("Choose a paper above to enable the run.")
    if not run_clicked:
        return

    active_stages = [s for s in STAGES if s != "insights" or settings.enable_insights]

    ledger_column, log_column = st.columns([1, 1.4])
    ledger_slot = ledger_column.empty()
    status_slot = log_column.empty()
    ledger_slot.markdown(
        ledger_html({}, settings, active_stages), unsafe_allow_html=True
    )

    try:
        pipeline = Pipeline(settings, configure_logging=False)
    except RuntimeError as exc:  # missing API key
        st.error(str(exc))
        return

    final_state: dict = {}
    try:
        with st.spinner("Agents are working…"):
            for snapshot in pipeline.stream(source, document=document):
                final_state = snapshot
                ledger_slot.markdown(
                    ledger_html(snapshot, settings, active_stages), unsafe_allow_html=True
                )
                node = str(snapshot.get("current_stage", ""))
                status_slot.markdown(
                    f'<span class="chip">now</span> {NODE_LABELS.get(node, node) or "starting"}',
                    unsafe_allow_html=True,
                )
    except PaperLoadError as exc:
        st.error(f"Could not read that paper. {exc}")
        return
    except RPAError as exc:
        st.error(f"The run stopped: {exc}")
        return

    status_slot.markdown('<span class="chip">done</span>', unsafe_allow_html=True)

    brief = final_state.get("brief")
    result = RunResult(
        brief=brief,
        state=final_state,  # type: ignore[arg-type]
        status=str(final_state.get("status", "failed")),
        run_id=pipeline.run_id,
        duration_seconds=(brief.stats.duration_seconds if brief and brief.stats else 0.0) or 0.0,
    )
    st.write("")
    show_results(result)


if __name__ == "__main__":
    main()
