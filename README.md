# Research Paper Analyzer

A multi-agent system that reads an academic paper and produces a **reviewed research brief**:
metadata, a full analysis, a 150–200 word executive summary, a structured citation list and
practical takeaways — with every section scored by a quality reviewer that can send it back.

Built with **LangGraph**. Works with Anthropic, OpenAI, Gemini or Groq, and ships with an offline
mock provider so you can run the whole workflow in ten seconds without an API key.

```
analysis  : 8.5/10 after 1 attempt(s)   Evidence grounding: 4/4 fragments found verbatim
summary   : 5.0/10 → sent back → 8.4/10 after 2 attempt(s)
citations : 8.5/10 after 1 attempt(s)   Reference grounding: 12/12 located in source
insights  : 8.0/10 after 1 attempt(s)
status: completed
```

---

## Contents

- [What it produces](#what-it-produces)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Setup](#setup)
- [Usage](#usage)
- [How quality control actually works](#how-quality-control-actually-works)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Design decisions](#design-decisions)
- [Testing](#testing)
- [Limitations and known issues](#limitations-and-known-issues)

---

## What it produces

A single research brief in Markdown and JSON:

1. **Paper metadata** — title, authors, year, venue, DOI/arXiv id, keywords
2. **Executive summary** — one paragraph, 150–200 words (enforced, not requested)
3. **Research analysis** — problem, hypothesis, methodology, datasets, experiments, findings, limitations
4. **Citations and references** — every reference, structured, with the works the paper depends on flagged
5. **Key insights** — takeaways, implications, applications, open questions
6. **Quality-control appendix** — per-stage scores, full iteration history, run statistics and cost

See [`samples/sample_brief.md`](samples/sample_brief.md) for a complete example.

---

## Architecture

![Agent workflow](docs/architecture.svg)

*(Mermaid source: [`docs/architecture.mmd`](docs/architecture.mmd) · regenerate the SVG with
`python docs/make_diagram.py`)*

Six agents:

| Agent | Role |
| --- | --- |
| **Boss Agent** | Orchestrator. Loads the paper, extracts metadata, delegates to each specialist, decides `retry` / `proceed` / `accept-below-threshold` after every review, classifies failures as fatal or degradable, and assembles the final brief. |
| **Paper Analyzer** | Methodology, hypothesis, datasets, experiments, findings, limitations — plus verbatim evidence fragments the reviewer checks against the source. |
| **Summary Generator** | The executive summary, written from the *approved* analysis rather than the raw PDF. |
| **Citation Extractor** | The reference list, structured, with key works flagged. |
| **Key Insights** (bonus) | Practical takeaways from the approved analysis and summary. |
| **Review Agent** | Scores every draft on accuracy, completeness, clarity and grounding; writes actionable feedback; sends work back below the threshold. |

Every generator node is paired with a review node, and every review node ends in a **conditional
edge** with three outcomes: retry the same agent, proceed to the next stage, or abort. The retry
counter lives in graph state, so the loop is bounded by construction — the Boss Agent refuses a
fourth attempt regardless of what the reviewer says.

---

## Quickstart

No API key required — this runs the entire graph offline against the bundled sample paper:

```bash
git clone <your-repo-url> && cd research-paper-analyzer
pip install -r requirements.txt
python -m rpa selftest
```

```
  brief assembled    : ok
  metadata extracted : ok
  analysis present   : ok
  summary present    : ok
  citations present  : ok
  insights present   : ok
  reviews recorded   : ok
  markdown renders   : ok

selftest PASSED
```

---

## Setup

**Requirements:** Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Then put a key for **one** provider in `.env`:

```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

`.env` is git-ignored, and no key is ever read from source or written to a log.
Cheap defaults are used per provider (`claude-haiku-4-5`, `gpt-4o-mini`, `gemini-2.5-flash`,
`llama-3.3-70b-versatile`). Groq is reached through its OpenAI-compatible endpoint, so it needs
no extra dependency.

Optional: `pip install -e .` gives you an `rpa` command instead of `python -m rpa`.

---

## Usage

### Command line

```bash
# A local PDF
python -m rpa analyze paper.pdf

# An arXiv link (abstract URLs are rewritten to the PDF automatically)
python -m rpa analyze https://arxiv.org/abs/1706.03762

# Raise the bar and allow more retries
python -m rpa analyze paper.pdf --threshold 8.5 --max-retries 3

# Pick a provider, skip the bonus agent, print to stdout
python -m rpa analyze paper.pdf --provider openai --no-insights --print

# Offline dry run of the full workflow
python -m rpa analyze samples/sample_paper.txt --provider mock
```

Output lands in `output/<paper-slug>.md` and `.json`. Exit codes: `0` clean, `1` completed with
warnings, `2` failed.

<details>
<summary>All flags</summary>

| Flag | Meaning |
| --- | --- |
| `--text "..."` | Analyse raw text instead of a file or URL |
| `--provider` | `anthropic` · `openai` · `gemini` · `groq` · `mock` |
| `--model` | Model override |
| `--threshold` | Approval score, 1–10 (default 7) |
| `--max-retries` | Retries per agent (default 2) |
| `--no-insights` | Skip the bonus Key Insights agent |
| `--strict` | Fail the stage instead of accepting a below-threshold draft |
| `--out` | Output directory (default `output/`) |
| `--format` | `md` · `json` · `both` |
| `--print` | Print the brief to stdout |
| `--quiet` / `--log-level` | Control console output |

</details>

### Web interface

```bash
streamlit run app/streamlit_app.py
```

Upload a PDF, paste a URL or paste text, then watch the **review ledger** fill in live: each
stage shows every attempt, its score on a ten-notch marking scale, and the reason a rejected
draft was sent back. Tabs for the brief, the analysis, the citation table and the full
quality-control trail, with Markdown/JSON download buttons.

### Python API

```python
from rpa import Pipeline, Settings, render_markdown

pipeline = Pipeline(Settings.from_env())
result = pipeline.run("https://arxiv.org/abs/1706.03762")

print(result.status)                              # completed
print(result.brief.summary.executive_summary)
print(render_markdown(result.brief))
```

### Docker

```bash
docker build -t rpa .
docker run --env-file .env -p 8501:8501 rpa                      # UI
docker run --env-file .env rpa python -m rpa analyze paper.pdf   # CLI
```

---

## How quality control actually works

This is the part worth reading. Reviewing with an LLM alone has a well-known failure mode: the
judge is agreeable, and it cannot count. So every draft passes through **two layers**.

**1. Deterministic validators** (`src/rpa/agents/reviewer.py`, zero tokens). They check what code
checks better than a model:

| Stage | Hard checks |
| --- | --- |
| Analysis | Findings and experiments are non-empty; methodology is substantive; **every "verbatim" evidence fragment is searched for in the paper** — if most are missing, the score is capped at 4.0 |
| Summary | **Word count is inside 150–200**; single paragraph; takeaway under 30 words |
| Citations | **Each extracted reference is matched back to the paper's reference block**; extraction covers ≥60% of the entries actually present; at least one key work flagged |
| Insights | Three or more takeaways; no filler phrases ("more research is needed"); concrete applications listed |

A failed hard check **caps the achievable score**, which forces a retry no matter how
enthusiastic the LLM judge was. The cap is a ceiling applied to the final score, not advice.

**2. The LLM reviewer** scores accuracy, completeness, clarity and grounding against a source
excerpt, lists issues, flags unverifiable statements and writes feedback addressed to the agent
that must fix the draft.

The two are merged into one `ReviewResult`. Both the validator notes and the judge's feedback are
sent back with the retry, alongside the previous draft, so a revision is a targeted edit rather
than a fresh roll of the dice:

```
REVISION REQUEST (attempt 2)
A quality reviewer rejected your previous draft. Fix exactly what is listed and
keep everything that was already correct. Do not start over.

REVIEWER FEEDBACK:
...
Automated checks that must be satisfied:
- Executive summary length: 96 words (required 150-200).
- Length requirement violated: rewrite to land between 150 and 200 words.

YOUR PREVIOUS DRAFT:
{...}
```

If the LLM reviewer itself fails, the validators alone still produce a verdict — quality control
degrades rather than disappears.

---

## Configuration

Everything is environment-driven (see `.env.example`) and overridable per run by CLI flag or UI
control.

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` / `LLM_MODEL` | `anthropic` / provider default | Which model to use |
| `QUALITY_THRESHOLD` | `7` | Score a draft must reach to be approved |
| `MAX_RETRIES_PER_AGENT` | `2` | Extra attempts after the first |
| `ACCEPT_BEST_EFFORT` | `true` | Keep the best draft when retries run out (vs. fail the stage) |
| `ENABLE_INSIGHTS` | `true` | Bonus Key Insights agent |
| `CONTEXT_TOKEN_BUDGET` | `12000` | Per-agent prompt budget |
| `MAX_PAPER_CHARS` | `400000` | Hard ceiling on ingested text |
| `LLM_REQUESTS_PER_MINUTE` | `30` | Client-side rate limit |
| `LLM_MAX_API_RETRIES` | `4` | Transport retries on 429/5xx/timeout |

---

## Project structure

```
src/rpa/
├── config.py            Settings: env-driven, immutable, per-run overrides
├── state.py             LangGraph state schema + merge reducers
├── schemas.py           Pydantic models for every agent output (also the prompt contract)
├── prompts.py           Every prompt in the system, in one reviewable place
├── graph.py             Nodes, conditional edges, retry routing
├── pipeline.py          Runner used by the CLI, the UI and the tests
├── report.py            Markdown + JSON rendering of the brief
├── cli.py               analyze / selftest / version
├── errors.py            Transient vs fatal exception hierarchy
├── logging_utils.py     Console logging + JSONL run trace
├── agents/
│   ├── boss.py          Orchestration policy, routing decisions, final assembly
│   ├── specialists.py   The four sub-agents + metadata extractor
│   ├── reviewer.py      LLM rubric scoring + deterministic validators
│   └── base.py          Shared agent machinery (schema, revisions, decoding)
├── ingest/
│   ├── loader.py        PDF/URL/text loading, cleaning, arXiv handling
│   ├── sections.py      Heading detection, canonical sections, reference splitting
│   └── context.py       Per-agent context slices, budgeting, map-reduce condensation
└── llm/
    ├── base.py          Rate limiting, backoff, usage and cost accounting
    ├── providers.py     Anthropic / OpenAI / Gemini / Mock
    ├── structured.py    Structured generation with a self-repair pass
    └── json_utils.py    Lenient JSON recovery

app/streamlit_app.py     Web UI with the live review ledger
docs/                    Architecture diagram (SVG + Mermaid + generator)
samples/                 Synthetic sample paper and the brief generated from it
tests/                   67 tests, all offline
```

---

## Design decisions

**Why LangGraph.** The assignment's core requirement is conditional routing on a review score with
a bounded retry loop. That is a state machine, and LangGraph expresses it directly: the retry
counter is a state field, the routing rule is a conditional edge, and the whole thing is
inspectable. A crew-style abstraction would have hidden exactly the control flow being asked for.

**Why the stages are sequential, not parallel.** The brief allows either. Each stage genuinely
consumes the previous one — the summary is written from the *approved* analysis, insights from the
approved summary — which grounds them far better than three agents guessing from the raw PDF at
once. The state reducers are nevertheless merge-safe (`merge_dict`, `merge_history`), so fanning
the three downstream agents out is a small change if latency ever matters more than grounding.

**Why deterministic validators sit under the LLM reviewer.** A model asked "is this summary
150–200 words?" will confidently say yes about a 96-word summary. Word counts, containment checks
and coverage ratios are code's job; judgement is the model's job. Splitting them is what makes the
review loop fire on real problems instead of firing at random.

**Why each agent gets a different slice of the paper.** Stuffing 40 pages into every prompt is
expensive and counter-productive — recall drops in the middle of long contexts. The citation
extractor gets the reference list, the analyzer gets method and results, the summariser gets
abstract, conclusion and the approved analysis. Oversized input is condensed map-reduce style
before truncation is even considered.

**Why the schema is rendered from Pydantic.** The prompt's output contract and the validator are
generated from the same models, so they cannot drift apart. A validation failure is fed back to
the model once as a repair instruction, which removes nearly all schema drift for the price of one
small call.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest                 # 67 tests, offline, ~1 second
ruff check src app tests
python -m rpa selftest
```

The suite runs the *real* compiled graph against a scripted mock provider, so routing, retries and
failure handling are genuinely exercised. Covered scenarios include:

- a low-scoring draft sent back and recovering on the retry;
- the reviewer's feedback and the previous draft actually reaching the retry prompt;
- an agent that never improves being stopped at `1 + max_retries` and accepted best-effort;
- **a dead Paper Analyzer aborting the run** (analysis is critical) while a dead Citation
  Extractor only degrades the brief;
- metadata extraction failing and falling back to a guessed title;
- the LLM reviewer failing and the deterministic validators still gating the stage;
- every validator rule, and the JSON recovery paths (code fences, trailing commas, raw newlines).

CI runs lint, tests and the offline selftest on Python 3.10 and 3.12
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Limitations and known issues

- **Scanned PDFs are not supported.** There is no OCR step; the loader detects an image-only PDF
  and tells you to run `ocrmypdf` first rather than silently producing an empty brief.
- **Section detection is heuristic.** Headings vary across arXiv, IEEE and journal templates.
  When no headings are found the agents receive the full text instead of targeted excerpts, and
  the brief carries a warning saying so. Two-column PDFs with unusual layouts can interleave text.
- **Reference matching is prefix-based**, so a reference the model reformats heavily may be
  reported as ungrounded even when it is real. This biases toward false alarms, which cost a
  retry rather than a wrong brief.
- **Very long papers are condensed, and condensation loses detail.** Papers over
  `MAX_PAPER_CHARS` (400k) are truncated outright, with a warning in the brief.
- **The reviewer is the same model family as the agents**, so it shares their blind spots. The
  deterministic validators exist precisely to cover that gap, but they cannot catch a plausible
  misreading of a method section.
- **Cost figures are estimates** from a hard-coded price table; they are for orientation, not
  billing.
- **No persistence.** Each run is independent — there is no checkpointer, so an interrupted run
  restarts from the beginning. LangGraph's checkpointer would drop in cleanly if that mattered.
- **The committed `samples/sample_brief.md` was generated with the mock provider** (see
  [`samples/README.md`](samples/README.md)); the wording is canned, though the review scores and
  grounding checks in its appendix are real.

---

## License

MIT — see [LICENSE](LICENSE).
