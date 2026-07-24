# Architecture

A closer look at how the system is put together, for anyone reading the code or extending it.
The short version lives in the [README](README.md); this is the design record.

---

## 1. The shape of the problem

The assignment asks for four things that pull against each other:

1. a **boss agent** that delegates and combines;
2. **specialist sub-agents** with distinct jobs;
3. a **review agent** that scores work and triggers regeneration below a threshold;
4. **bounded iteration** — retries must not loop forever.

Points 3 and 4 make this a state machine, not a chat. There is a mutable record (which drafts
exist, how many attempts each has had, what the reviewer said) and a transition rule that reads it.
Everything below follows from taking that seriously.

---

## 2. Component map

```
                       ┌────────────────────────────────────┐
   Settings ──────────►│              Pipeline              │◄────── BaseLLM
   (env + overrides)   │  owns the LLM client and the graph │        (provider-agnostic)
                       └───────────────┬────────────────────┘
                                       │ compiles
                                       ▼
                            ┌──────────────────────┐
                            │   LangGraph app      │
                            │  nodes + cond. edges │
                            └───────┬──────────────┘
                                    │ reads / writes
                                    ▼
                            ┌──────────────────────┐
                            │      GraphState      │
                            └───────┬──────────────┘
                                    │ consumed by
        ┌───────────────┬───────────┴───────────┬────────────────┐
        ▼               ▼                       ▼                ▼
   BossAgent       SubAgent × 4            ReviewAgent      ContextBuilder
   (policy)        (generation)         (LLM + validators)  (what each agent sees)
```

Nothing above the LLM layer knows which provider is in use; nothing below `Pipeline` knows whether
it was started from the CLI, the UI or a test.

---

## 3. State

`rpa/state.py` defines one `TypedDict` shared by every node. Nodes return **partial** updates and
reducers merge them, so each node declares only what it changed.

| Field | Type | Notes |
| --- | --- | --- |
| `run_id`, `source`, `settings`, `started_at`, `status`, `current_stage` | run identity | `status` ∈ `running` / `completed` / `completed_with_warnings` / `failed` |
| `document`, `sections`, `metadata` | ingested paper | `sections` is the canonical-name map |
| `analysis`, `summary`, `citations`, `insights` | drafts | validated Pydantic models, or `None` after a failure |
| `reviews` | `dict[stage, list[ReviewResult]]` | merged by concatenation — this is the audit trail |
| `attempts` | `dict[stage, int]` | **the loop bound** |
| `approved`, `accepted_below_threshold`, `feedback`, `stage_errors` | `dict[stage, …]` | merged, newest wins |
| `errors`, `warnings`, `events` | append-only lists | `events` drives the CLI progress lines and the UI ledger |
| `brief` | `ResearchBrief` | assembled at the end |

Reducers: `merge_dict` (newest wins), `extend_list` (append-only), `merge_history` (per-stage list
concatenation). They exist even though the current graph is sequential, because they are what makes
a parallel fan-out safe later.

---

## 4. Nodes and edges

| Node | Does | Leaves via |
| --- | --- | --- |
| `ingest` | Load PDF/URL/text, clean, split into sections, raise structural warnings | edge → `metadata` |
| `metadata` | Extract the bibliographic header; never fatal (falls back to a guessed title) | edge → `analyze` |
| `analyze` / `summarize` / `extract_citations` / `derive_insights` | Run one sub-agent; record draft, attempt number, and any error | edge → matching review node |
| `review_*` | Score the draft (validators + LLM), record approval, feedback and retry budget | **conditional edge** |
| `combine` | Boss assembles the brief, stage reports and run stats | edge → `END` |
| `fail` | Assemble whatever was approved into a partial brief, mark the run failed | edge → `END` |

Each conditional edge maps three route keys:

```python
{"retry": <same generator node>, "next": <next stage generator | combine>, "fail": "fail"}
```

The router asks the Boss Agent for a decision and then applies one extra rule:

```python
decision = boss.decide(state, stage)        # retry | proceed | accept_below_threshold
if decision == "retry":                      return "retry"
if draft is None and boss.is_fatal(stage):   return "fail"
return "next"
```

`boss.decide` is the whole policy in one place:

```python
if approved:                        return "proceed"
if attempts < 1 + max_retries:      return "retry"
if accept_best_effort:              return "accept_below_threshold"   # warn, keep best draft
return "proceed"
```

Because `attempts[stage]` is incremented inside the generator node and read by the router, the
loop is bounded by construction. `recursion_limit_for()` computes a LangGraph recursion limit that
allows exactly the configured budget plus slack, so a wiring bug surfaces as a clean error rather
than a runaway bill.

**Fatal vs degradable.** `CRITICAL_STAGES = {"analysis"}`. Everything downstream consumes the
analysis, so losing it aborts the run — but even then the Boss assembles a partial brief so the
user gets the metadata and any completed sections. Losing citations or insights only adds an entry
to `errors` and a warning to the brief.

---

## 5. Review: two layers

`ReviewAgent.review()` merges two independent judgements.

**Deterministic validators** run first, cost nothing, and return a `ValidatorOutcome(notes,
score_cap)`. The cap is a ceiling on the *final* score:

```python
final_score = min(llm_score, score_cap)
verdict = "approve" if final_score >= threshold else "revise"
```

| Check | Stage | Cap on failure |
| --- | --- | --- |
| Evidence fragments found verbatim in the paper (<50%) | analysis | 4.0 |
| Evidence fragments partially found (<80%) | analysis | 6.5 |
| No findings extracted | analysis | 5.0 |
| Summary outside 150–200 words | summary | 5.0 |
| Summary is a list, not a paragraph | summary | 6.0 |
| <50% of references matched to the source | citations | 4.0 |
| <60% of the reference entries extracted | citations | 6.0 |
| No key work flagged | citations | 6.5 |
| <3 takeaways, or filler phrases present | insights | 6.0 |

The grounding checks are the interesting ones. The analyzer is *required* by its prompt to return
short verbatim fragments; the validator normalises whitespace and punctuation and searches for
them in the source. The citation validator does the same against the reference block, and compares
the count against `split_references()`'s own estimate of how many entries are present. Neither
check needs a model, and neither can be talked out of its verdict.

**The LLM reviewer** then scores accuracy, completeness, clarity and grounding against a source
excerpt, with the validator notes handed to it as established facts. If that call fails, the
validators alone produce the verdict (`reviewer: "validator"`).

Whatever blocked the draft — judge feedback, validator notes, or both — is written into
`feedback[stage]`, which the next generation attempt receives alongside its previous draft.

---

## 6. Context engineering

Each agent gets a purpose-built view of the paper rather than the whole thing:

| Agent | Context |
| --- | --- |
| Metadata | first page only (~1.5k tokens) |
| Paper Analyzer | front matter + method/experiments/results/conclusion, **reference list removed** |
| Summary Generator | abstract + conclusion + the *approved* analysis JSON |
| Citation Extractor | the reference block + in-text citation contexts (for judging which works are key) |
| Key Insights | approved analysis + summary + limitations — no raw paper needed |
| Review Agent | the draft + a stage-specific grounding excerpt |

When a selection still exceeds the budget, `ContextBuilder.fit()` condenses it **map-reduce**
style — chunk on paragraph boundaries, condense each chunk with an instruction to preserve claims,
numbers and names, recurse at most once — and only truncates if that fails. Truncation keeps the
head and tail (`truncate_middle`), because methods and conclusions live at the ends.

---

## 7. Prompts

All prompts live in `rpa/prompts.py` so they can be reviewed as a set. House rules:

- role → task → hard rules → output contract;
- grounding stated as a prohibition ("if it is not in the excerpt, write null"), which models obey
  far more reliably than "be accurate";
- the JSON contract is **rendered from the Pydantic model** (`schema_hint()`), so prompt and
  validator cannot drift;
- retries carry the reviewer's feedback verbatim plus the previous draft, framed as a targeted
  edit ("fix exactly what is listed, keep what was correct, do not start over").

---

## 8. LLM layer

`BaseLLM` handles everything cross-cutting once: a token-bucket rate limiter, exponential backoff
with jitter on transient errors, usage accounting and cost estimation. Providers implement a
single `_call()` and classify their SDK exceptions into `LLMTransientError` (retry) or
`LLMFatalError` (do not). SDKs are imported lazily, so installing one provider is enough.

JSON mode differs per provider — OpenAI `response_format`, Gemini `response_mime_type`, Anthropic
an assistant prefill of `{` — and that difference is hidden behind `json_mode=True`.

`generate_structured()` parses leniently (code fences, trailing commas, control characters inside
strings), validates against the Pydantic model, and on failure sends the *validation error itself*
back as a repair instruction once. The repair prompt carries the error, not the paper, so it is
cheap.

Groq reuses `OpenAILLM` with a different `base_url`, which is all an OpenAI-compatible
endpoint requires — the same trick works for Together, Fireworks or a local vLLM server.

`MockLLM` implements the same interface with scripted per-tag replies. It is what makes the test
suite fast and free, and what makes `--provider mock` a genuine end-to-end demonstration rather
than a stub.

---

## 9. Failure handling

| Failure | Handling |
| --- | --- |
| 429 / 5xx / timeout | Backoff and retry inside `BaseLLM` (4 attempts, jittered) |
| Bad key, unknown model | `LLMFatalError` immediately, with a readable message |
| Malformed JSON from an agent | One repair call; then the node records the error and the reviewer scores it 0, which triggers a normal retry |
| Agent never recovers | Stopped at `1 + max_retries`; fatal for analysis, degraded otherwise |
| Reviewer unavailable | Validators alone produce the verdict |
| Metadata extraction fails | Title guessed from the first line; warning attached |
| Scanned PDF, unreadable file, dead URL | `PaperLoadError` before any tokens are spent, with a suggested fix |
| Paper over the size ceiling | Truncated, warning recorded in the brief |

Every one of these paths has a test.

---

## 10. Observability

- **Console** — Rich-formatted progress: each draft, each review score, each verdict.
- **JSONL trace** — `logs/run-<run_id>.jsonl`, one object per event with token counts, latencies,
  scores and verdicts. This is what you read when an agent misbehaves.
- **The brief itself** — the quality-control appendix carries the full iteration history, so the
  reader of the deliverable can see how much to trust each section.
- **Run statistics** — calls, tokens in/out, duration, estimated cost.

---

## 11. Extending it

**Add a sub-agent.** Write a Pydantic output model, a system prompt and a `SubAgent` subclass
(~15 lines), add a stage brief to `STAGE_BRIEFS`, a validator to `reviewer.validate()`, an entry to
`STAGE_NODES`, and append the stage name in `build_graph()`. Routing, retries, reporting and the UI
pick it up automatically.

**Add a provider.** Subclass `BaseLLM`, implement `_call()`, map its exceptions, register it in
`get_llm()`.

**Run the downstream stages in parallel.** Fan out from `review_analysis` to the three generators
and fan in with `add_edge([...], "combine")`. The reducers already tolerate concurrent writes; the
trade-off is that summary and insights lose their dependency on approved upstream output.

**Persist runs.** Pass a LangGraph checkpointer to `graph.compile()` in `build_graph()`; the state
is already the single source of truth for resumption.
