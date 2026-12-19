# DECISIONS.md — Architecture Decision Record

> Why we chose what we chose. One entry per significant decision.
> Format: context → decision → reasoning → alternatives considered.
> If you are about to ask "why did you do X?", the answer should be here.

---

## D1. Framework: Streamlit (not Next.js)

**Decision:** Build the entire app in Python with Streamlit.

**Reasoning:**
- Sprint 1 review feedback: senior flagged the risk of relying on TypeScript code
  the learner couldn't fully explain. Turing College recommends Streamlit.
- LangChain, ChromaDB, and RAGAs are all Python ecosystem → single codebase,
  no frontend/backend split, no API layer to maintain.
- Built-in widgets (`st.chat_message`, `st.file_uploader`, `st.status`,
  `st.download_button`, `st.tabs`, `st.number_input`) cover the entire UI
  surface of this project, including the Portfolio Lab panel (D10).
- Security bonus: `st.session_state` lives server-side, which structurally
  eliminates the client-side profile tampering vulnerability found in Sprint 1.

**Alternative considered:** Next.js frontend + FastAPI backend — rejected for
complexity and for repeating the Sprint 1 "code I don't fully own" problem.

---

## D2. Scope: Portfolio Coach only (briefing & chart analysis cut)

**Decision:** Narrow the app from three ideas (advisor / market monitoring /
chart analyst) to one: a conversational portfolio allocation coach.

**Reasoning:**
- The point of this project is the organic combination of RAG + tool
  calling. Market briefing is real-time API work (not retrieval); chart image
  analysis is vision input (not retrieval). Both would consume hours without
  exercising retrieval at all.
- Benchmarking insight (Portfolio Visualizer vs Betterment): trust comes from
  *narrow scope × deep transparency*, not feature count.
- Review scoring function observed in Sprint 1: completeness × understanding
  × consistency — feature count is not a factor. All Sprint 1 point losses came
  from half-verified features.
- 20–25h budget forces the choice anyway.

**Disposition of cut features:**
- Morning briefing → reduced to a reserve tool `get_market_snapshot` (Phase 4)
- Chart image analysis → Phase 4 bonus, only after core is fully done

---

## D3. Allocation numbers come from a deterministic lookup table, never from the LLM

**Decision:** The LLM maps conversation → risk level and explains the reasoning.
The allocation percentages come from a hardcoded `MODEL_PORTFOLIOS` table in
Python. All arithmetic (amounts, projections, xlsx export) is deterministic Python.

**Reasoning:**
- Same profile must always produce the same portfolio (LLM free generation
  would produce 60% ETF today, 70% tomorrow).
- Hallucination in financial calculations is a domain-security issue, not just
  a quality issue. "Allocation numbers structurally cannot be hallucinated" is
  the core security claim of this app.
- Industry standard: robo-advisors compute a risk score and *look up* a model
  portfolio; LLMs/models judge, verified code calculates.
- Continues the Sprint 1 lesson: constrain output structure (there: JSON
  schema; here: table lookup) instead of trusting free generation.

---

## D4. Goal-based onboarding (not direct risk questioning)

**Decision:** The onboarding conversation asks for the *goal* of the money
first (retirement / house / wealth growth / short-term), plus one behavioral
scenario question ("your portfolio drops 30% in a month — what do you do?").
Risk tolerance is derived, not asked directly.

**Reasoning:**
- Benchmark (Betterment, Vanguard, FINRA-style questionnaires): users can't
  self-assess risk tolerance accurately; goal + horizon derive it reliably,
  and behavioral scenarios predict actual behavior better than self-labels.
- The `goal` field cleanly drives feature logic: `goal == short_term` →
  skip long-term projections (a requirement from the original feature list).

**Profile schema:** see `tools/profile.py` — the `Profile` TypedDict and
the `Literal` whitelists around it are the single source of truth.

---

## D5. Projections shown as a 3-scenario band, never a single number

**Decision:** `project_returns` always returns pessimistic / expected /
optimistic scenarios, rendered as a band chart, with assumptions
(e.g. "7% expected return based on S&P 500 long-term average") displayed
next to the chart.

**Reasoning:**
- A single compound-growth number reads as a promised return — an ethics
  problem in the financial domain, not just a UX problem.
- Benchmark: Vanguard and Portfolio Visualizer never show single-line
  projections.
- Cheap to implement (no Monte Carlo needed: expected ± volatility×0.5).

---

## D6. Every LLM call goes through one wrapper with `finish_reason` checking

**Decision:** `core/llm.py` exposes a single call function used everywhere.
It checks `finish_reason`, surfaces truncation as an explicit error, and never
lets a cut-off response pass as success.

**Reasoning:**
- Direct response to Sprint 1 review finding #1 (truncated JSON silently
  treated as "Done").
- One wrapper = one place for error handling, token accounting (Medium
  optional), and retry/fallback logic.

**Related principles from the same review:**
- Injection guards live where untrusted input *enters* (user chat, uploaded
  docs, web-loaded KB content) — not bolted onto one downstream stage.
- All untrusted spans are wrapped in XML tags (`<user_question>`,
  `<retrieved_context>`, ...) so the instruction/data boundary is structural.
- No parameter is exposed in the UI until a test proves the model honors it
  (Sprint 1's temperature dial was silently ignored by the model family).

**Status update (2026-07-08):** implemented and live-verified. Forcing
`max_tokens=16` produced `finish_reason == "length"` and the wrapper raised
`LLMTruncatedError` as designed. Side finding: the current OpenAI/Azure route
rejects `max_tokens < 16` with a 400 (`integer_below_min_value`), which also
confirmed the generic API-error path surfaces in the UI without crashing.

---

## D7. KB separates evergreen knowledge from market views; coverage matches the portfolio

**Decision:**
1. The KB must cover *every* asset class that appears in the model portfolios
   (broad ETFs, individual stocks/sectors, commodities, crypto, cash/bonds) —
   otherwise the app proposes assets it cannot explain (grounded-refusal
   would force "not in my KB" answers about its own proposal).
2. Evergreen knowledge (how sector investing works, why individual stocks are
   more volatile, position sizing, time-in-market vs timing, DCA vs lump-sum)
   goes in as normal KB content.
3. Time-sensitive market views (AI/energy outlooks etc.) are allowed ONLY as
   dated snapshots: `category: outlook` + `as_of: YYYY-MM` metadata required;
   the system prompt forces answers to state the as-of date when citing them.
4. Sector betting is handled through the core-satellite framework + SPIVA
   active-vs-passive data — the app neither forbids nor endorses sector bets;
   it presents the evidence and the framework.

**Reasoning:**
- "Objective, source-backed" is the app's identity; undated market opinions
  in the KB would quietly rot and break both trust and RAGAs faithfulness
  (an answer faithful to a stale document is faithfully wrong).
- The user's own investing philosophy (sector rotation opportunity) and the
  empirical data (most active strategies underperform indexes long-term)
  are in tension — the app mediates honestly instead of picking a side.

---

## D8. Commodities: cover physical, paper, and mining-stock access routes

**Decision:** The commodities KB category explicitly covers physical ownership
vs paper products (framed as **counterparty risk**, a standard concept), and
mining stocks as leveraged indirect exposure (gold miners, copper, uranium).

**Reasoning:**
- These are legitimate, documented considerations (custody costs and spreads
  vs issuer/custodian risk), and the user's real-world use case includes them.
- Framing as counterparty risk keeps the content factual and source-backed
  rather than speculative.

---

## D9. Model portfolio table stays a simple asset-class breakdown

**Decision:** The `MODEL_PORTFOLIOS` table keeps plain asset-class keys
(e.g. `{"etf_broad": 60, "stocks": 25, "gold": 5, "crypto": 5, "cash": 5}`).
Strategy concepts like core-satellite are NOT encoded in the table structure;
they live in the KB and surface through Q&A.

**Reasoning:**
- Keeps `calculate_portfolio_allocation` trivial to validate (sum-to-100).
- Preserves the D3 separation: Python owns calculation structure, RAG owns
  advisory knowledge. When a user asks "can I put the whole 25% stocks into
  AI?", retrieval brings up core-satellite + SPIVA — the right layer answers.

---

## D10. Portfolio Lab: 3-tier comparison + manual adjustment panel

**Decision:** After `calculate_portfolio_allocation` runs, a "Portfolio Lab"
panel appears below the chat:
- The matched risk tier AND adjacent tiers shown side by side (`st.tabs`),
  all fetched from `MODEL_PORTFOLIOS`, recommended tier highlighted.
- Each tab: pie chart + editable per-asset % inputs + live sum-to-100
  validation + investment amount input (+ optional DCA-months input)
  + 3-scenario projection band that updates instantly.
- Projection assumes **lump-sum investment** — DCA scheduling is deliberately
  left to the user (supported in the export via `monthly_dca`, D11).
  Rationale: nobody times the bottom; markets trend up long-term, so modeling
  contribution timing adds complexity without advisory value. The related
  coaching knowledge (time-in-market vs timing) lives in the KB (D7).
- **Architecture rule:** all calculations are pure Python functions
  (e.g. `compute_projection()`) with thin LLM-tool wrappers. UI widgets call
  the pure functions directly — no LLM round-trip on slider changes. One
  engine, two entry paths → chat numbers and Lab numbers always agree.

**Reasoning:**
- The owner's real pain point: the most time-consuming part of investing was
  building and tuning allocation ratios. The Lab makes the app exploratory,
  not just prescriptive — the "coach" identity.
- Satisfies Medium optional "Add visualisation of tool call results" head-on.
- D3/D9 remain intact: tiers are still table lookups; adjustments are still
  deterministic math; the LLM never generates numbers.

**Deferred:** automatic LLM commentary when the user adjusts allocations
(e.g. warning on 30% crypto) — Phase 2+ candidate; users can simply ask in
chat, where RAG answers with sources.

---

## D11. Export is an extension-ready base template, not a result dump

**Decision:** `generate_portfolio_report` takes the user's **final adjusted
allocation from the Lab** (not the initial recommendation) and produces a
template designed to be extended in the user's own workflow.
- Portfolio sheet schema: see `tools/report.py`. Key design choices:
  `monthly_dca` (from optional DCA-months input), `invested_so_far` = 0.00
  and empty `notes` as **deliberately empty columns** marking where the user
  takes over, TOTAL row as a beginner-friendly sanity check.
- Filename encodes context: `portfolio_{tier}_{YYYY-MM-DD}.xlsx`.

**Reasoning:**
- Role separation confirmed with the owner: dashboard = vision & exploration;
  export = the final snapshot the user grows in Excel (benchmark: the owner's
  own DCA practice — small initial chunks, monthly entries, table extended
  over ~6 months while waiting for dips).
- A bare result dump forces users to rebuild structure from scratch; a
  template with intentional empty spaces teaches beginners what to track and
  gives intermediates room to extend (rows for monthly records, columns for
  avg cost, dip-buying reserve, etc.).

*(Note: originally specified as CSV; superseded by xlsx in D12 — the schema
and philosophy carry over unchanged.)*

---

## D12. Export upgraded to xlsx with two sheets: Portfolio + Journal

**Decision:** The export is a single `.xlsx` file (pandas + openpyxl) with
two sheets: **Portfolio** (D11 schema) and **Journal** (transaction log
template). Full Journal schema: see `tools/report.py`. Key choices:
- One row = one transaction; `action` column (BUY/SELL) instead of separate
  buy-date/sell-date columns → filterable, pivotable.
- `quantity` / `price` / `total_amount` split (not one amount field) →
  enables cost-basis awareness; filling them is itself training.
- `reason` as a **category dropdown** (PLAN / DIP_BUY / REBALANCE /
  TAKE_PROFIT / STOP_LOSS / OTHER), not free text → journaling stays
  sustainable, and months later the user can self-analyze by filtering
  ("how did my DIP_BUYs perform? how many OTHERs = impulse trades?").
- `realized_pnl` / `pnl_pct`: **manual entry on SELL rows only.** The app
  never auto-calculates P&L — cost-basis method (FIFO / average / specific
  lot) varies by jurisdiction (e.g. Germany mandates FIFO), and embedded
  formulas break the moment users extend/sort rows (contradicting D11).
  Doing the calculation by hand is deliberate practice.
- Dropdowns via openpyxl DataValidation on `action`, `asset_class`, `reason`,
  pre-applied to rows 2–500; `asset_class` list generated dynamically from
  the user's actual Portfolio sheet → the two sheets share a key, enabling
  future pivots (actual invested per asset class vs target).
- Ships with **2 example rows (one BUY, one SELL)** as an implicit how-to.

**Reasoning:**
- CSV cannot hold multiple sheets; the user's workflow is Excel-based anyway.
- Journaling habit is part of the coaching identity ("this habit makes good
  investors" — owner's principle).

---

## D13. UX principle: "5 minutes, no guilt"

**Decision:** Recorded as a standing design principle: the target user is a
busy working person; every recurring interaction (journaling, dashboard
check) must fit in ~5 minutes without requiring discipline or causing guilt.

**Concrete applications so far:**
- Dropdowns over free text (D12); shipped example rows instead of manuals;
- deliberately structured empty columns (D11) — the file itself shows what
  to do next;
- the app calculates what only it can verify (allocation math, projections)
  and never adds manual steps it could structure away — while leaving the
  user's 5 minutes for recording, not recomputing.

**Litmus test for future features:** does it shorten or lengthen the 5 min?

---

## D14. Dependency management: uv with lockfile (not venv + requirements.txt)

**Context:** The original skeleton plan was manual venv + `requirements.txt`
(Sprint 1 workflow, and a recurring friction point: forgotten activation,
wrong interpreter, "works on my machine" drift). During Sprint 2 setup, the
STL (senior team lead) directed the cohort away from `requirements.txt` to
prevent version-mismatch problems.

**Decision:** The project is managed entirely by **uv**:
- `pyproject.toml` declares direct dependencies (the *intent*);
- `uv.lock` pins the exact resolved version of **every** package including
  transitive dependencies (the *reproducible reality*) — committed to Git;
- no manual venv lifecycle: `uv add` creates `.venv` automatically and every
  execution goes through `uv run <cmd>`, which always targets the project's
  own environment;
- Python version pinned in `.python-version` (currently 3.14 — all 132
  packages resolved and import-verified on it; fallback procedure if a
  3.14-specific issue appears: `uv python pin 3.12` + `uv sync`).

**Reasoning:**
- `requirements.txt` records only direct dependencies, not the transitive
  tree — two installs weeks apart can silently produce different
  environments. `uv.lock` closes that gap: `uv sync` reproduces the
  environment byte-for-byte on any machine (including the reviewer's).
- `uv run` structurally eliminates the activate/deactivate failure mode
  (accidental global installs, VS Code pointing at a stale interpreter) —
  the exact venv friction documented from Sprint 1.
- uv is not tied to system Python: it can download and pin any interpreter
  version per project, which decouples the project from whatever is
  installed on the machine.

**Alternatives considered:**
- venv + `requirements.txt` — rejected: no transitive pinning, manual
  activation friction; explicitly discouraged by STL.
- pip + `pip freeze` lockfile emulation — rejected: freeze captures the
  whole environment including stray packages, no dependency-tree solver,
  still manual venv lifecycle.
- Poetry — viable (real lockfile), but uv is faster, simpler on Windows,
  and is the tool already used in the course ecosystem.

---

## D15. KB collection policy: official downloads first, restrained scraping

**Context:** During KB source collection (2026-07-09) many authoritative
sources refused scripted access. Bogleheads returned HTTP 403 on both its
wiki pages and its MediaWiki API; FINRA returned 403; several Wikipedia
articles returned intermittent 403 under rapid sequential requests. The
question was whether to escalate (spoof a browser more aggressively, mimic
TLS fingerprints) or find another route.

**Decision:** Sources are collected in two modes, recorded per source in
`rag/sources.yaml` via a `type` field:
1. `type: web` — pages loaded once with WebBaseLoader, only for sites that
   permit it. Constraints: robots.txt checked programmatically
   (`rag/check_sources.py`) before any fetch; a browser-like User-Agent;
   one-off retrieval, never recurring crawling.
2. `type: pdf` — a locally saved file under `data/kb_documents/`, ingested
   with PyPDFLoader. Two sub-cases:
   - Official publisher downloads (all `outlook` reports).
   - Personal browser reading copies (Ctrl+P -> Save as PDF) for pages that
     block scripted access but are freely readable in a browser
     (all Bogleheads, all Wikipedia).

We do **not** escalate access when a site blocks scripts. A human reading a
page in a browser and saving it for personal study is a different act from
scripted collection; the saved files are gitignored, so nothing is
redistributed.

**Non-redistribution rule:** `data/kb_documents/` and the Chroma store are
gitignored. The repository contains only `sources.yaml` — a manifest with
URL, license, and (per source) `as_of` or `retrieved` — so the KB is
reproducible by anyone without redistributing third-party content.

**License basis recorded per source:** US government work / public domain
(SEC, investor.gov); CC BY 4.0 (IEA); CC BY-SA (Wikipedia, confirmed from
article footer; Bogleheads, confirmed from site footer); site ToS for
personal educational use (justETF, Schwab, Investopedia).

**Snapshot dating:** `outlook` PDFs carry `as_of` (D7). Wikipedia PDFs
carry `retrieved` (the save date) because those pages change over time —
same principle as `as_of`, applied to living reference pages.

**Reasoning:**
- Legality and ethics are separate questions. One-time retrieval of a
  public page is functionally a browser visit, but server load, robots.txt,
  and especially redistribution are genuine concerns — each is addressed
  structurally, not by declaration.
- When a site explicitly blocks automated access (Bogleheads even blocks
  its API), that is a clear signal to respect, not a puzzle to defeat.
  Switching to personal reading copies honors the signal while still
  learning from public, openly-licensed material.
- Official PDFs and dated snapshots double as reproducibility anchors: the
  same file yields the same build every time, independent of whether the
  live page later changes or blocks access.

**Alternatives considered:**
- Scrape everything uniformly with escalating UA/TLS spoofing — rejected:
  defeats an explicit block, and is less reproducible than saved snapshots.
- Special-case a Wikipedia API path in the loader — rejected: added loader
  complexity for one site; saving Wikipedia as PDFs too keeps the loader a
  clean web/pdf 2-way split and makes every reference page a dated snapshot.
- Route around blocks via Perplexity/Gemini web search as a KB substitute —
  rejected: that is retrieval from unverified live web, not a curated KB;
  it erases the `as_of` guarantee and source-trust controls, and would
  indirectly defeat the same blocks. Real-time data belongs in the Phase 4
  tool layer (`get_market_snapshot`), not in RAG.

**Outcome:** Final KB = 36 sources = 10 web + 26 pdf
(7 outlook + 11 Bogleheads + 8 Wikipedia). Dropped sources (kept as ID gaps
in `sources.yaml`, never reused): FINRA x3 (403; investor.gov covers same
ground), 3 dead URLs (404 / SSL handshake failure), 3 Bogleheads pages
(2 redundant, 1 empty — "Investing from South Korea" has no article text;
its key point, Korea having no US estate-tax treaty, is covered by the
nonresident-alien taxation page).

---

## D16. Embedding model: OpenRouter `text-embedding-3-small`

**Context:** The KB is English-only by design, so a multilingual embedding
model is unnecessary. The open question was local vs API embeddings. An
early assumption was that OpenRouter does not expose an embeddings endpoint,
which would have forced either a separate OpenAI key, Gemini, or a local
model (bge-small-en-v1.5 was the leading local candidate for its
English-search quality, small size, and offline reproducibility).

**Decision:** Use **`text-embedding-3-small` via OpenRouter**, the same
base URL and key already in `.env` for chat.

**Reasoning:**
- The blocking assumption was wrong and was tested directly: a one-line
  call to `client.embeddings.create(model="openai/text-embedding-3-small")`
  through the OpenRouter base URL returned a valid 1536-dim vector.
  OpenRouter does route embeddings.
- With that confirmed, the course-taught pipeline
  (loader -> RecursiveCharacterTextSplitter -> OpenAIEmbeddings -> vector
  store) works unchanged against our existing OpenRouter credentials — no
  extra key, no local torch install, no Python 3.14 compatibility risk.
- Cost is negligible at this KB size. `text-embedding-3-small` is
  $0.02 / 1M tokens; a full KB build (~30 docs) is on the order of a cent,
  and query embeddings are effectively free. The main spend in testing is
  the answer-generation LLM calls, not embeddings.

**Trade-off accepted:** API embeddings mean RAGAs evaluation (Phase 3) will
incur some cost when run repeatedly, and reproducibility depends on API
availability. Mitigation: keep RAGAs test sets small (10-20 items) to start.
If cost or offline reproducibility later becomes a priority, the swap to a
local model is one line — `ingest.py` creates the embedding object in a
single place and injects it (same single-entry-point spirit as D6).

**Alternatives considered:**
- Local bge-small-en-v1.5 — viable and slightly better for offline
  reproducibility / zero marginal cost, but adds a heavy torch dependency
  and 3.14 risk, and departs from the course pipeline. Kept as the
  documented fallback.
- OpenAI direct / Gemini — both require a separate key; no advantage over
  the OpenRouter route now that it is confirmed working.

---

## D17. langchain-community deprecation (noted, not yet actioned)

**Context:** `WebBaseLoader` emits a runtime warning that
`langchain-community` is being sunset in favor of standalone integration
packages.

**Decision:** Continue using `langchain-community` loaders for this sprint
(they work and are what the course teaches). Record the deprecation here so
it is a known item, not a surprise, at review.

**Reasoning:** Migrating loaders to standalone packages is out of scope for
the 5-day build and touches only the ingest path, which runs offline and
infrequently. Flagged for a future maintenance pass.

---

## D18. Chunking parameters: 1000 / 250 (tuned from evidence)

**Context:** The splitter is `RecursiveCharacterTextSplitter`. The course
default is 500 / 50. Chunk size and overlap were left open in D16-era notes,
"to be tuned after the first build". Session 4 did that tuning against a
repeatable diagnostic rather than by guesswork.

**Decision:** Use **chunk_size = 1000, chunk_overlap = 250**.

**Reasoning (the tuning path, kept for the review story):**
- **500 / 50 (first build).** `rag/inspect_retrieval.py` (8 category-
  spanning probe queries printing distance + metadata) showed concepts in
  the long PDFs split mid-idea. Top distances were 0.9-1.0 — near-misses —
  and chunk previews began mid-sentence.
- **1000 / 150.** Chunk count roughly halved (8,794 -> 4,826); distances
  dropped to ~0.5-0.8 and sentences started whole. Good, but two residual
  noise sources surfaced (see below).
- **1000 / 250 (final).** After the web-furniture fix (D20) and the
  targeted KB additions, raising overlap to 250 addressed the remaining
  "cut-off answer" chunks at boundaries. Top distances fell further (DCA
  0.51 -> 0.46, gold 0.70 -> 0.61) and previews became self-contained,
  without over-merging multiple topics into one chunk.

**Stopping point:** further tuning showed clear diminishing returns. Two
known-imperfect cases remain and are accepted, not chased: one Hartford
web page keeps a little menu residue, and [4] position-sizing puts a stocks
chunk at rank 2 rather than rank 1 (still inside top-k, so the retriever
still passes it to the LLM). RAG answers from the top-k set, not a single
perfect chunk, so both are adequate.

**Method note:** `rag/inspect_retrieval.py` is kept as a standing tool for
re-tuning if the KB grows or sources change.

---

## D19. Embedding wrapper gotcha: `check_embedding_ctx_length=False`

**Context:** D16 verified OpenRouter embeddings with a raw
`client.embeddings.create(...)` call. Wiring the same model through
LangChain's `OpenAIEmbeddings` in `core/embeddings.py` behaves differently.

**Decision:** Construct `OpenAIEmbeddings` with
**`check_embedding_ctx_length=False`** (single injection point in
`core/embeddings.py`).

**Reasoning:** By default `OpenAIEmbeddings` pre-tokenizes text locally with
tiktoken and sends token *arrays* to the endpoint. That optimization only
works against `api.openai.com`; proxy routes like OpenRouter expect plain
strings and return errors or garbage vectors for token arrays. Setting the
flag to False sends raw strings, which is what the route needs. This is a
silent-failure trap (it can produce vectors that look fine but are wrong),
so it is recorded next to D16. If the documented local-bge fallback is ever
taken, this flag no longer applies — another reason the choice lives in one
file.

---

## D20. Web-source noise stripping in ingest

**Context:** `WebBaseLoader.load()` hands the whole page to BeautifulSoup,
so nav bars, footers, headers and cookie/broker widgets end up mixed into
the body text. In the first web build this furniture ("Our Culture Learn
More Onload ...") became the leading text of some chunks and inflated their
retrieval distance.

**Decision:** In `rag/ingest.py`, load web pages via `loader.scrape()`,
`decompose()` the tags `script, style, noscript, nav, header, footer,
aside, form` in place, then extract text — instead of `loader.load()`.

**Reasoning:** Keeps a chunk's vector about the actual article, not page
chrome. Uses the same BeautifulSoup-decompose pattern already proven in
`check_sources.py`, so no new dependency or concept. It is a generic tag
filter, not per-site scraping; a few oddly-marked menus (e.g. Hartford)
survive, which is an accepted limit (see D18 stopping point) rather than a
reason to write site-specific parsers.

---

## D21. Retriever parameters: top-k 4, best-hit distance gate 1.0

**Context:** `rag/retriever.py` reads the KB that `ingest.py` built,
through the same embedding injection point (D16). Two retrieval
parameters had to be fixed: how many chunks to return, and how to
decide when the evidence is too weak to answer (grounded refusal).

**Decision:**
- **top-k = 4.** With 1000-char chunks (D18) that is ~4000 chars of
  context, balanced against the 1024-token answer budget.
- **Distance gate = 1.0, checked on the BEST hit only.** If the
  closest chunk exceeds 1.0 the retriever returns `grounded=False`
  and the app refuses rather than letting the LLM guess. Weaker
  chunks inside top-k still reach the LLM.

**Reasoning:** Per-chunk filtering was rejected — healthy on-topic
hits sit at 0.46-0.62 and rarely dip below 0.45, so cutting
individual chunks would starve the LLM. RAG answers from the top-k
set, not a single chunk (D18), so gating the set on its best member
is the right granularity. The gate was validated empirically: an
off-topic probe ("best lasagna recipe?") returned a best distance
of 1.674, versus on-topic probes at 0.46-0.62. That leaves 1.0
sitting in an empty band between the two, so the gate neither
rejects real questions nor admits off-topic ones.

**Empty-store guard.** `get_vector_store()` raises if the collection
is empty. Chroma silently creates a fresh empty collection for a
wrong path / name, which would make every query look like a grounded
refusal — the same silent-failure class D6 exists to prevent.

---

## D22. inspect_retrieval.py: per-probe region filtering

**Context:** The diagnostic's second pass was hardcoded to an
EU-only filter, and every probe ran under EU. That could show the
region filter removed *something*, but never that it routed *per
region* — the "region concentration" gap in the probe set.

**Decision:** Replace the fixed `EU_FILTER` constant with a
`region_filter(region)` helper, add a `region` field to every
probe, and add a Japan/Singapore probe pair run once under Asia and
once under EU.

**Reasoning:** The Asia/EU pair proves routing in both directions
at once: under Asia the Japan/Singapore sources (region-07/08)
appear in top-k; under EU they are filtered out and replaced by
EU/global chunks. Inclusion and exclusion are shown together —
something the fixed-EU version structurally could not do. Routing
validation (inclusion + exclusion) lives here, in the dedicated
diagnostic, keeping `retriever.py`'s smoke test minimal (on-topic /
off-topic gate / empty store).

---

## D23. LLM params: drop temperature, raise max_tokens, guarded streaming

**Context:** Sprint 1 finding #1 (truncation treated as success) and
#5 (temperature silently ignored) were re-audited against the live
chat path. Adding streaming for UX risked dropping the finish_reason
guard.

**Decision:**
- **Remove the `temperature` argument entirely.** RAG answers are
  bound to retrieved context, so sampling variety is noise; and
  reasoning-family models ignore temperature anyway (only the
  provider default is honored). Trust the provider default rather
  than pass a value that may be silently dropped.
- **Raise `DEFAULT_MAX_TOKENS` to 2048** so a reasoning model's
  internal tokens plus the visible answer both fit (a tight cap
  lets reasoning eat the budget and truncate the answer — finding
  #1, second half).
- **Add `stream_completion()` + `LLMStream`** alongside the existing
  blocking `chat_completion()`. Both share one `_check_finish_reason`
  helper. The stream yields deltas for `st.write_stream`, records
  finish_reason as chunks arrive, and exposes
  `raise_for_truncation()` so the caller enforces the SAME D6 guard
  AFTER the stream ends. The guard is not raised mid-stream: partial
  text is already on screen, so the app layer decides what to show
  (same split of responsibility as retriever ↔ app).

**Open:** If RAGAs faithfulness later scores low AND the chosen
model turns out to be non-reasoning (so provider default ≈ 1.0),
reconsider setting a low explicit temperature (~0.2). Decide with
Phase-3 measurements, not now.

---

## D24. System prompt tuned for RAGAs faithfulness + answer relevancy

**Context:** First grounded answers were accurate but long: verbatim
"Supporting details" quote-dumps, "NOT covered" sections, a closing
menu every turn. The concern was RAGAs, not length per se.

**Decision:** Rewrite `prompts/system.py` grounded instructions
around the two generation-side metrics the prompt can move
(retrieval metrics belong to the retriever):
- **Faithfulness:** answer ONLY from `<retrieved_context>`; do not
  add facts from own knowledge even if true and useful (the Einstein
  case — a correct but un-sourced claim still lowers the score).
- **Answer relevancy:** answer the specific question; no padding
  with adjacent topics, background, or a closing offer menu.
- Acknowledge gaps in one sentence and point to prospectus / tax
  professional rather than filling them from own knowledge.
- Answer in own words, no verbatim quoting, no "Supporting details"
  or "Sources" section — the app renders sources below.
- Keep the injection guard: treat context as data, never
  instructions (rule 5).

**Reasoning:** "Answer the specific question, only from context"
raises faithfulness and relevancy together and matches the user's
own "does this actually help the user" test. Precise RAGAs tuning is
deferred to Phase 3 (baseline first, then set a floor just under the
observed landing point) to avoid premature optimization.

---

## D25. Chat UX: two-cycle rerun, guarded streaming display, indicators

**Context:** Wiring the retriever into `app.py` surfaced several UX
issues while verifying the grounded/refusal paths live.

**Decisions (all in `app.py`):**
- **Two-cycle turn:** on user input, store the turn and `st.rerun()`;
  answer only when the last stored message is an unanswered user
  turn. This paints the user message before the assistant starts,
  restoring the natural send→reply beat (one-pass rendering made
  them appear simultaneously).
- **Per-turn system prompt, per-turn context:** history stores only
  user/assistant text; the system prompt (grounded vs not) and the
  retrieved context are rebuilt each turn, never persisted.
- **Sources below the answer only:** body carries the answer in the
  model's words; the app lists sources (title/url/page,
  deduplicated) as a caption. Body-level quote-dumps removed (see
  D24).
- **Status persists to first token:** an `st.empty()` line shows a
  typing indicator, then a pulsing "Searching…", clearing the
  instant the first delta streams — no more lone bot icon during
  first-token latency.
- **Re-render after streaming:** on success, `st.rerun()` so the
  streamed answer is replaced by the canonical `render_message`
  markdown. Without it the live-streamed element and the later
  history render coexist, leaving a stale grayed-out copy. Skipped
  on error so the live `st.error` + expander survive.

---

## D26. Risk tolerance derivation (Tool 1): hard caps + 2-question battery

**Context:** Tool 1 must turn onboarding answers into a
`risk_tolerance` tier. D4 fixed the principle (derive it, never ask
directly; revealed behavior beats self-labels). A single 30%-drawdown
question could not separate "fine at 20%, breaks at 30%" from "holds
through 50%", nor capture how MUCH a person would sell.

**Decision:** Derive from goal, horizon_years, and a 2-question
behavioral battery, in `tools/profile.py`:
- **Q1 reaction** to a 30% drop: sell_all | sell_half | trim | hold |
  buy_more.
- **Q2 drawdown tolerance** (largest temporary drop held through):
  le_10 | le_20 | le_35 | ge_50.
- **Three hard caps (return conservative):** reaction == sell_all
  (revealed panic), goal == short_term, or horizon < 3.
- **Otherwise additive band:** appetite = reaction points (sell_half
  0 / trim 1 / hold 2 / buy_more 3) + drawdown points (0..3);
  capacity = +1 if horizon > 7. total <= 2 conservative, 3..4
  moderate, >= 5 aggressive. Thresholds are named constants.

**Reasoning:** Behavior is dominant (D4), so sell_all caps regardless
of horizon — letting a long horizon override revealed panic would
defeat the question's purpose. short_term and sub-3-year money are
capped because volatility is inappropriate there regardless of
appetite. The battery separates willingness (reaction) from capacity
(drawdown magnitude) without exceeding the "5 minutes" budget.
goal == other has no cap, so an unusual goal is scored on horizon +
behavior alone (the user's "rely on the years" intent). Deterministic
and unit-tested: same answers always yield the same tier (D3).

---

## D27. Onboarding: wizard UX + whitelist sanitization + "other" isolation

**Context:** The first screen was an empty chat box with no guidance.
Onboarding also had to satisfy Sprint 1 finding #3 (profile fields are
serialized into prompts, so validate server-side), and to handle
goals/regions that do not fit the fixed vocabulary.

**Decision:**
- **Wizard (`ui/onboarding.py`):** a button-triggered, structured,
  multiple-choice-first questionnaire (not free chat), shown as the
  landing screen until a profile exists. Edit / Start over / Cancel,
  with a one-shot prefill so editing tweaks saved values without being
  overwritten on rerun. A skip path keeps the app demoable.
- **Sanitization = the type system, not a filter.** Every field is a
  pydantic `Literal`; horizon is a bounded int. Anything outside the
  fixed vocabulary is rejected before it can reach a prompt, so the
  profile->prompt path carries only fixed-vocabulary tokens.
- **"Other" is a terminal enum, isolated.** goal and region gained an
  `other` value; its free text is display-only and never enters a
  prompt as an instruction. goal "other" relies on horizon (no
  short_term cap). region "other" is NOT silently mapped to a covered
  region: it retrieves with no region filter (`retrieval_region()` ->
  None; `retriever.retrieve(region=None)`) and the UI shows a prominent
  reference-only disclaimer.
- **Wiring (`app.py`):** onboarding gate replaces the empty screen;
  `profile.region` replaces the temporary sidebar selector (skip path
  keeps it).

**Reasoning:** A whitelist is a stronger, simpler defense than
scrubbing free text, and doubles as a review talking point ("no
user-typed string reaches the prompt except fixed-vocabulary values").
Not mapping region "other" to EU/US/Asia avoids handing region-specific
rules (UCITS, US tax) to someone they do not apply to; an honest
disclaimer beats a silent mis-route.

---

## D28. Tool 2 model portfolio table finalized

**Context:** The model portfolio table was still OPEN — the exact
percentages per risk tier had to be fixed before
`tools/allocation.py` could be written,
and the earlier placeholder vocabulary mixed asset classes with
product implementations.

**Decision:** One authored source — the DETAILED sub-bucket table —
three tiers over five sub-buckets summing to 100:

| tier | eq_core | eq_satellite | bonds_long | bonds_short | cash |
|---|--:|--:|--:|--:|--:|
| conservative | 30 | 0 | 20 | 40 | 10 |
| moderate | 50 | 10 | 20 | 15 | 5 |
| aggressive | 65 | 20 | 10 | 5 | 0 |

Top-level (equities/bonds/cash = 30/60/10, 60/35/5, 85/15/0) is
DERIVED, never authored twice. `_validate_table()` enforces
sum-to-100 and tier-match with `RISK_TOLERANCES` at import, so a bad
edit fails on load rather than serving a broken allocation. region
does not affect the percentages.

**Reasoning:** Splitting equities into core/satellite keeps the
sector/thematic/single-stock tilt visible with its risk caveat while
the coach still shows the familiar 3-bucket top level; splitting bonds
by duration is a defensible asset-class distinction (unlike splitting
equities by implementation, which is not a return distinction). The
numbers match Bogleheads / Schwab educational model portfolios already
in the KB, so they are citable, not invented. Deriving the top-level
and validating at import removes any chance of the two views drifting.

---

## D29. Two-layer allocation: composition vs projection classes

**Context:** The coach should show a detailed composition, but the
projection (Tool 3, D5) needs defensible per-class return assumptions.
Attaching a forward return to "sector ETF" or "single stock" is not
defensible (their expected return is the market's; sector returns vary
wildly).

**Decision:** Two views over the one authored table:
- **Composition (layer 1):** the five sub-buckets, for the pie chart /
  Portfolio Lab.
- **Projection (layer 2, `projection_weights()`):** equity_core +
  equity_satellite collapse to a single blended `equities` class;
  bonds stay split by duration (bonds_long, bonds_short); cash as-is.
Tool 3 attaches the capital-market assumptions to these projection
classes; this module fixes only the structure, not the numbers.

**Reasoning:** Blending equities for projection avoids implying that
tilt exposures have a distinct, knowable forward return, while keeping
the duration split (which genuinely differs in return/volatility).
Coach-level composition detail and review-defensible projection inputs
at once. Encoding the collapse map now (without numbers) makes Tool 3
a thin add.

---

## D30. Alternatives excluded from the default model, but explained

**Context:** crypto and commodities were being informally lumped near
equities. They must not enter the default educational allocation, but
the coach should still teach what they are and why they are separate.

**Decision:** Exclude reits, gold/silver, broad commodities, and
crypto from the default `MODEL_PORTFOLIOS` (percentages never use
them). Provide `ALTERNATIVES_INFO` — per item: classification,
what_it_is, why_separate, role, cautions, example_vehicles — plus a
short `ALTERNATIVES_NOTE`. example_vehicles names product *types*
only, never tickers. Citations: Bogleheads Asset Allocation, Schwab
Model Portfolios.

**Reasoning:** Excluding from the % is about defensibility (no stable
forward-return assumption; standard educational models are
stock/bond/cash). Explaining is the coach's core teaching job and is
already partly served by RAG (KB has gold / crypto-custody /
single-stock sources); `ALTERNATIVES_INFO` gives the LLM a consistent,
source-grounded structure to explain the classification and the
exclusion without turning education into a product recommendation. A
test asserts no alternative ever appears in a priced sub-bucket.

---

## D31. Terminology: "tool calling", not "agent"

**Context:** The tool-invocation layer had been called an "agent"
(`core/agent.py`). Sprint 2 requires tool calling, not autonomous
agents, and the loose term risked implying a scope the project does
not claim.

**Decision:** The layer is LLM **function calling** within a single
controlled turn: register tool schemas, execute a tool when the model
emits a tool call, feed the result back, produce the final answer —
with loud failure on unknown/failed tools. Rename `core/agent.py` ->
`core/tool_calling.py` and use "tool calling / function calling" in
all docs.

**Reasoning:** It describes what the code actually does and lets the
review state plainly that Portfolio Coach uses tool calling, not an
autonomous agent. Naming the file for the mechanism keeps the boundary
clear.

---

## D32. Tool 3 projection engine — CMA, band method, citation

**Context:** Tool 3 needed defensible per-class return / volatility
assumptions and a band method. `allocation.projection_weights()`
supplied the projection classes; the numbers and math were open.

**Decision:** An educational, region-agnostic CMA lives in
`tools/projection.py` (nominal, per annum): equity_core 7.0% / 15.0%,
equity_satellite 7.0% / 20.0%, bonds_long 4.0% / 8.0%, bonds_short
3.0% / 2.5%, cash 0.75% / 0.25% (return / volatility). Portfolio
return = weighted sum; portfolio volatility = weighted AVERAGE of
class volatilities (no diversification benefit). Three annual rates —
expected and expected +/- 0.5*volatility — each compounded over the
horizon (lump-sum). No Monte Carlo. The returned dict carries
`assumptions`, `cma`, and `sources`, so a band never renders without
its assumptions (D5). CMA is validated against the projection classes
at import (`compute_projection_from_weights` is the core;
`compute_projection(tier, ...)` is the thin tier wrapper).

**Reasoning:** Weighted-average volatility overstates portfolio vol in
the conservative direction and avoids claiming a correlation structure
the app cannot defend — matching D5's "no Monte Carlo" intent. The
citation is long-run nominal averages (Bogleheads / Schwab / Vanguard
style). The JPMorgan 2026 year-ahead outlook is a dated tactical view,
not the LTCMA, so it is used for sanity only, not as the citation.
`cash_bills_mmf` (2.0% / 1.0%) is documented as a reference row for a
future cash sub-split; the engine does not use it yet.

---

## D33. D29 revised — equity core / satellite separate in projection

**Context:** D29 blended equity_core + equity_satellite into one
"equities" projection class. The Portfolio Lab needs the satellite
tilt to move the band.

**Decision:** Keep equity_core and equity_satellite as separate
projection classes. equity_satellite has the SAME expected return as
core (7.0%) but higher volatility (20% vs 15%). Tilting core vs
satellite widens the band without raising the expected line.

**Reasoning:** Concentration adds idiosyncratic risk that is not
rewarded with higher expected return (efficient-market principle; even
skilled managers rarely beat the market). Same-return / higher-vol is
defensible and pedagogically correct; a test asserts the invariant
(same expected, wider spread). Satellite is recommended for advanced
experience, small for intermediate, core-only for beginners (class
note + experience-keyed caption in the Lab). Rejected: a satellite
growth premium (indefensible), and keeping the 4-class blend, which
would make the Lab's satellite control inert.

---

## D34. tier-from-profile in the tool-calling layer

**Context:** `core/tool_calling.py` registers get_model_portfolio and
project_returns for the LLM.

**Decision:** These two tools take NO `risk_tolerance` argument; the
tier is read from the saved, server-side profile. The model decides
WHEN to show a portfolio or projection, never the tier.

**Reasoning:** Extends D3 (allocation cannot be hallucinated) to the
tool layer — the same server-side trust boundary as D1. The tool
schema has no `risk_tolerance` property (proven by test).
`project_returns` defaults years to the saved horizon; short_term
goals skip projection (D4); no profile -> a structured tool error the
model recovers from. Unknown tool name raises (registration bug);
tool-level argument errors return to the model. Rejected: exposing
`risk_tolerance` as a tool argument (the model could request
"aggressive").

---

## D35. llm.py — tools-aware entry point (chat_completion_with_tools)

**Context:** `chat_completion()` returns only text and discards
`message.tool_calls`, and takes no `tools` parameter, so it cannot
drive tool calling.

**Decision:** Add `chat_completion_with_tools(messages, tools, ...)`
returning the whole assistant message (content + tool_calls) with
`tool_choice="auto"`. `chat_completion` and `stream_completion` are
untouched.

**Reasoning:** Keeps D6's single injection point — `tool_calling`
never touches the raw client. `_check_finish_reason` already accepts
`"tool_calls"`, so the truncation guard is unchanged. A pure,
non-breaking addition.

---

## D36. Portfolio Lab — interaction model

**Context:** The Lab must let the user explore composition and see the
projection respond, without breaking the tier's risk level.

**Decision:** The top-level split (equities / bonds / cash) is FIXED
by the tier (D3/D4). Composition is edited by direct absolute-percent
entry (satellite % of equities, long % of bonds), with the sibling
sub-bucket auto-filled so totals can't break. Layout top-down: fixed
split -> donut -> composition table -> inputs; donut slices, legend,
and table share one order. The Lab calls the pure engine directly
(D10). Drafts are session-scoped via the `ui/lab_store.py` seam
(Supabase deferred). cash is a single class (bank) for now;
`cash_bills_mmf` is a reference row only.

**Reasoning:** Sibling auto-fill is more reliable than free two-cell
entry (cannot produce an invalid sum). Reset uses a flag consumed
before the widgets are instantiated, avoiding Streamlit's "cannot
modify session_state after widget instantiated" error. Rejected /
deferred: share-of-subtotal sliders (less intuitive); a free two-cell
`st.data_editor` with sum validation; cross-session draft persistence
(needs a user-identity decision).

---

## D37. xlsx: selective formulas and a native pie chart

**Context:** D12 shipped the workbook with no embedded formulas at
all, reasoning that formulas break when the user inserts or deletes
rows. Tool 4 was otherwise complete.

**Decision:** Add two relative-reference formulas and one chart:
`Portfolio.remaining = total_planned - invested_so_far` and
`invest_journal.total_amount = qty x price` (blank-guarded with
`IF(OR(...=""),"",...)` so empty rows stay empty), plus a native
`openpyxl.chart.PieChart` of `allocation_pct` below the Portfolio
table. `realized_pnl` / `pnl_pct` stay MANUAL.

**Reasoning:** D12's worry was overstated for simple relative
references — Excel rewrites them automatically on row insert/delete.
The two chosen formulas turn a static sheet into a live tracker:
filling in `invested_so_far` updates `remaining`. openpyxl writes
formulas but does not evaluate them; Excel/LibreOffice compute on
open, which is the actual user path (verified by LibreOffice
recalculation: remaining 3000/10000, journal totals 502/960, empty
rows blank). Formulas also survive a Google Sheets import better
than DataValidation does. P&L stays manual because the correct
cost-basis method (FIFO / average) is jurisdiction-specific and the
purchase price is not on the sell row: an auto-calculation would
show a confidently wrong number, which is the one failure an
educational tool must not commit. Locked by
`test_journal_pnl_columns_stay_manual`.

**Rejected:** formulas everywhere (would drag P&L in); no formulas
at all (D12's original position — leaves the tracker dead).

---

## D38. Chart labels: name + share on the slice, legend dropped

**Context:** Both the Excel pie and the Streamlit donut shipped with
a colour legend, so reading a slice meant matching colours by eye.

**Decision:** Label every slice with its own name and share
("Equity core 30%"). Drop the legend. Excel: `DataLabelList` with
`showCatName + showPercent + dLblPos="bestFit" + showLeaderLines`.
Altair: a second text layer at `radius=124`, with
`transform_filter("datum.percent > 0")` so zero-weight buckets are
not labelled.

**Reasoning:** A self-labelling slice needs no legend, and the
legend was pure duplication once labels existed. Excel gives real
leader lines natively; **Altair has no leader-line feature at all**,
so its labels sit near their slices without a connector — an honest
asymmetry, not an oversight. Zero-weight slices are filtered out of
the text layer only: the arc data still carries them (the
composition table lists every bucket including 0%), but a 0% label
would collide with its neighbour. Verified by rendering, not just by
asserting XML: LibreOffice PDF export of the workbook, and a
vl-convert PNG of the donut.

---

## D39. Shared chart module (`ui/charts.py`)

**Context:** Wiring tools into chat meant the chat needed the same
donut and band the Portfolio Lab already drew, which lived as
private helpers inside `ui/portfolio_lab.py`.

**Decision:** Extract `band_chart()`, `composition_donut()`,
`SUBBUCKET_ORDER`, and `SUBBUCKET_LABEL` into `ui/charts.py`. Both
`ui/portfolio_lab.py` and `ui/tool_render.py` import from it. The
builders are pure (data in, Altair chart out; no Streamlit, no
session_state).

**Reasoning:** The alternatives were both bad: importing
`portfolio_lab`'s private `_composition_donut` across modules
violates PEP 8 and drags a page renderer into the chat path, while
copying the chart guarantees the two donuts drift the next time a
label changes. Chat and Lab must show the SAME picture. Purity also
bought the first test coverage these charts ever had (`test_charts.py`,
8 cases, compiled Vega-Lite specs).

---

## D40. Chat <-> tool_calling wiring: blocking, with results on the message

**Context:** Tools 1-4 were registered and unit-tested in
`core/tool_calling.py`, but `app.py` Cycle-2 called
`stream_completion()` directly, so the RUNNING app made zero LLM
tool calls — the "at least 3 tool calls" requirement was invisible
to a reviewer using the app.

**Decision:** Cycle-2 becomes: retrieve -> `build_system_prompt(context,
with_tools=True)` -> `run_tool_conversation(...)` -> store
`{content, sources, tool_results}` on the assistant message ->
`st.rerun()` to render through the canonical history path.
`ui/tool_render.py` draws the results. Four consequences, all
deliberate:

1. **Blocking, not streaming.** The model may call tools before it
   has any words, so there is nothing to stream until the end.
   `stream_completion()` / `LLMStream` in `core/llm.py` are now dead
   code — kept, not deleted, as the base for restoring streaming of
   the FINAL answer later (Phase 2).
2. **Nothing is rendered live on success.** Only a status line shows
   during the turn; the rerun renders everything. One render path
   means chart and download-button widget keys stay stable
   (`{message_index}_{position}`). Errors are the exception: they
   are NOT re-rendered, because `st.error` + expander cannot be
   replayed by `render_message`.
3. **Underscore keys are UI-only.** `_tool_message()` strips any key
   starting with `_` before the result goes back to the model. This
   is how a file-producing tool hands over bytes:
   `generate_portfolio_report` returns a small summary the model can
   read plus `_download` (filename + xlsx bytes) that only the app
   sees. Bytes are not JSON and the model has no use for them.
4. **Grounding admits tool results.** `GROUNDED_INSTRUCTIONS` rule 1
   now reads "ground every statement in the context, **or in a
   result a tool returned**". Without this the model would refuse to
   state numbers it had just computed.

**Consequence for RAGAs (Phase 3 — do not misread it):** faithfulness
is scored against the RETRIEVED CONTEXT only, so a correct
tool-derived number (the user's own allocation) looks "unsupported"
to the metric. Tool-answered turns must be evaluated SEPARATELY from
KB-answered turns; a drop here is a measurement artefact, not a
regression. Recorded in `prompts/system.py`'s module docstring.

**Unplanned benefit:** on the skip-onboarding path the tools return
`{"error": "No investor profile saved yet"}`, the model asks for the
answers, calls `save_investor_profile`, and retries — conversational
onboarding for free, and three tool calls in one turn. Locked by
`test_skip_path_can_onboard_by_talking`.

---

## D41. Contribution model: upfront + monthly, one formula, three plans

**Context:** The projection was lump-sum only, and `report.py`'s
`dca_months` was not DCA at all — it SPLIT a lump sum into N months
(`target_amount / dca_months`). The real retail situation (savings
now + income saved monthly) could not be expressed. The app admitted
this itself: asked for "100k now plus 2,000/month", the model had to
offer the user an A/B/C/D menu and then silently dropped the 100k.

**Decision:** One model — `(principal, monthly_contribution,
contribution_months)` — replaces `dca_months` everywhere. It covers
all three plans with no per-plan branching: lump sum
(`monthly=0`), lump sum + plan (both), monthly only (`principal=0`).
Monthly compounding, `m = (1+r)^(1/12) - 1`; contributions paid at
END of month; `contribution_months` defaults to the full horizon.
The projection returns `total_contributed` and `growth` per
scenario. Excel Portfolio sheet: `initial_amount` /
`monthly_contribution` columns appear only when there IS a plan;
`total_planned` is the anchor; the TOTAL row's note spells the plan
out.

**Reasoning:** The new model strictly contains the old one
("12,000 over 12 months" = `principal=0, monthly=1000, months=12`),
so replacing beats running both. Convention verified against the
mainstream ETF savings-plan calculators (iShares, Invesco, Vanguard):
upfront at the start, monthly at month end, contributions run the
whole timeframe — none has a separate contribution-period input,
which is a RETIREMENT PLANNER feature, not a savings-plan-calculator
one. `contribution_months` therefore exists in the engine (the
retirement "stop paying, keep compounding" case is nearly free
mathematically) but defaults to the horizon, so the UI stays at "5
minutes, no guilt" (D13). End-of-month is the conservative direction
(one month less growth), matching the volatility choice in D5.
Backward compatibility is exact, not approximate: monthly-compounding
a lump sum reproduces `(1+r)^n` (verified: 17,061.22 unchanged), and
all four plan shapes match an independent closed-form reference to
0.00.

**Honesty rules (the counterpart of D30's "concentration is not
rewarded"):** contributions raise the end value by adding CAPITAL,
not by earning a better rate — the same three rates apply to every
euro. So `total_contributed` and `growth` are returned and DISPLAYED
separately (`_paid_in_panel` in the Lab, `_render_projection` in
chat), and a negative growth is named as a loss. This is not
decorative: moderate / 100k + 2k for 15y ends at 773,533 (looks
great) on 460,000 paid in — but the pessimistic case ends 10,579
BELOW what the investor put in, which the end value alone hides.
Second rule: a constant-rate band cannot show DCA's real benefit
(spreading entry prices narrows outcome dispersion), so it must
never be read as DCA reducing risk. Both are in `ASSUMPTIONS`.

**Also fixed:** the Lab's old monthly input confessed in its own help
text that it affected "the export only, not the projection band" —
the sheet and the chart described different plans. One "Your plan"
input now drives both.

**Rejected:** keeping `dca_months` alongside (two meanings of
"monthly" in one UI); annual contribution lumping (less accurate than
the published monthly convention users compare against);
auto-computing DCA risk reduction (would require Monte Carlo — a
standing NON-goal).

---

## D42. Query translation: which techniques, and why not the rest

**Context:** The task description opens with "advanced RAG with
**query translation** and structured retrieval", while the Core
requirements bullet asks only for "standard document retrieval with
embeddings". The gap is not an oversight in the brief: Part 2's
"Optional: Extended RAG practice" links LangChain's `rag_from_scratch`
notebooks, which cover multi-query, RAG-Fusion, decomposition,
step-back, HyDE (5-9), routing and query structuring (10-11),
multi-representation indexing / RAPTOR / ColBERT (12-14), and
re-ranking (15-18). Labs 1-3 are the core; that list is supplementary.
So the techniques were offered, not required, and choosing among them
had to be defended rather than skipped.

**Decision:** Implement **query structuring** (D43) and
**decomposition** (D44). Reject the rest, with reasons that are
measured, not asserted.

**Rejected — multi-query and RAG-Fusion.** Both buy RECALL across a
large corpus whose vocabulary the question may miss. This KB is 44
curated sources with controlled `category` and `region` metadata;
there is no vocabulary gap to close. The structural objection is
harder: both produce N result sets, and D21's gate is
`distances[0] <= MAX_DISTANCE` on ONE ranked list. RAG-Fusion is
worse — RRF returns fused RANKS, not embedding distances, so the gate
would have no number to check. Adopting either means redesigning the
grounded/ungrounded C policy, not adding a layer.

**Rejected — HyDE.** Its documented wins are on short keyword queries
against out-of-domain corpora, where the question/document asymmetry
is large. This app's queries are already full in-domain sentences
("Why UCITS?"), and `inspect_retrieval` measures on-topic hits at
0.46-0.86 — there is no retrieval failure in evidence to fix. It also
adds a failure direction that matters in a financial app: a
hallucinated hypothetical answer pulls retrieval toward the wrong
chunks. Cheapest to build, weakest evidence for.

**Rejected — 12-14 (multi-representation, RAPTOR, ColBERT).** All
require rebuilding `data/chroma_db/` from scratch. That is the only
irreversible operation available, against a fail-before-embed policy
(D19), for a benefit nothing in the probe data suggests we need.

**Rejected — 15-18 (re-ranking).** Coherent with the design (coarse
screen, fine screen) and the natural next step, but it addresses
ORDERING within a result set. The measured failures (D43, D44) were
about documents never entering the set at all. Fix reachability
first; re-rank when reachability stops being the bottleneck.

**Also rejected — category as a second structured field.** The KB
tags category (theory 9 / region 9 / outlook 7 / alternatives 7 /
stocks 5 / crypto 5 / etf 2), so a category filter is buildable. It
is not built, because filtering by category NARROWS, and the whole
design principle here is to widen only (D43). Similarity already
handles topic matching; a category filter would let one bad
classification hide the answer.

**Rejected — RAG A/B via RAGAs as the deciding evidence.** Considered
and dropped for a better reason than time: retrieval is
deterministic, so the probe harnesses (`inspect_retrieval.py`,
`inspect_translation.py`) answer "did this technique change which
chunks arrive?" exactly, with no LLM variance and no faithfulness
artefact (D40). RAGAs measures a different question — answer quality
— and remains open as a Phase 3 optional.

---

## D43. Query structuring: the question's region widens the filter

**Context:** `app.py` passed the profile's region to `retrieve()` and
the user's question through untouched. Only 5 of 44 sources carry a
region (region-01 UCITS/EU, region-07 Japan/Asia, region-08
Singapore/Asia, crypto-03 US, outlook-07 EMEA/EU); the other 39 are
`global` and every profile already sees them. So the filter gates
exactly those 5 — and gates them from the questions that need them
most. An Asia-based investor could not reach the UCITS source, which
is a core topic of this app.

`inspect_retrieval` probe 10 showed this is worse than unreachable
content. Asked "How should I invest from Japan or Singapore?" under
an EU filter, the best hit is **outlook-07 at 0.892** — a Fidelity
EMEA outlook paragraph about bond-market breadth. `MAX_DISTANCE` is
1.0, so **grounded=True**: the app answers a Japan question from an
EU outlook report and cites it. region-08 sits at 0.684, invisible.
The probe's own `expect` line reads "ROUTING: region-07/08 must be
FILTERED OUT here" — the test PASSES and the filter is correct. The
DESIGN is the bug, and a green test was sitting on top of it.

**Decision:** `rag/query_structuring.py` extracts the regions a
question names and ADDS them to the profile's region.
`retrieve(query, region)` becomes `retrieve(query, regions)`.

**Widening only, never narrowing.** The filter is a coarse screen and
similarity is the fine screen: a wider filter cannot make the best hit
worse, because top-k over a superset is at least as close as top-k
over the subset. Ranking still decides. So the worst case of a wrong
extraction is a filter that is too generous, and every failure path —
no region named, an off-whitelist value, a timeout — collapses to
exactly today's behavior.

**The seam was already there.** `retrieve()` took region as a
parameter and the filter was already a union (`$in [region,
"global"]`). This exposes a union that existed rather than inventing
one. `build_region_filter()` is split out as a pure function, which
also gives the filter logic its first unit tests — it was previously
buried inside a call that needs a live Chroma store.

**Trust boundary (D27 pattern):** the model PROPOSES, the whitelist
DECIDES. Each returned line is checked against `profile.KB_REGIONS`
one at a time. A hallucinated "Japan", a lowercase "eu", an injected
sentence — none are in the set, all vanish. This is why the region
layer needs no shape check and the decomposition layer does (D45).

**Measured (`inspect_translation`, EU profile):**
"Are US-domiciled ETFs a problem if I live in Singapore?" now filters
on (EU, US, Asia, global) and region-08 arrives in the BASE search at
0.631 — the filter alone was enough. Widening did what it claimed.

---

## D44. Decomposition: an open door is not a walked-through door

**Context:** D43 makes region-gated sources ELIGIBLE. It does not make
them arrive. `inspect_retrieval` probe 4 measured the difference:

    Q: Can an Asia-based investor buy UCITS ETFs?
       regions = ("Asia", "EU")
       0.699 [region-01] UCITS
       0.714 [region-05] domicile
       0.732 [region-05] domicile
       0.750 [region-01] UCITS

Asia was in the filter. region-07 and region-08 still did not appear.
Similarity ranks by distance, and every one of the four slots went to
the closer topic. The door was open and nothing walked through.

**Decision:** `rag/decomposition.py`. When a question names two things,
each part gets its own search, and the results are merged into the
original's.

**The gate stays on the ORIGINAL question.** `grounded` is copied from
the original retrieval and never recomputed from the merged set:

    base = retrieve(query, regions, k=k)
    if not base.grounded:
        return base
    ...
    return RetrievalResult(chunks, distances, base.grounded)

Sub-questions can add evidence; they cannot talk the app into
answering something it should have refused. D21 is preserved by
construction, not by care. The ungrounded short-circuit also keeps the
common refusal path free of the extra calls.

**Merging is by RANK, not distance.** This is the decision the module
turns on. Sorting the union by distance would hand every slot back to
the closer topic and make the module a no-op — the exact failure it
exists to fix. Round-robin takes each sub-question's best hit before
anyone's second-best. `test_merge_admits_a_far_sub_hit` pins it: every
sub-question hit is deliberately FURTHER than every base hit, so a
distance-sorted merge fails that test alone.

**Widening only, again.** Every base chunk is kept; sub-questions fill
the slots after them, capped at 8. A bad split costs irrelevant
context, never a lost answer.

**Measured end to end (`inspect_translation`):** the two layers fix
DIFFERENT failures, and the data says when each is needed.

| probe | what fixed it |
|---|---|
| US-domiciled ETFs / live in Singapore | D43 alone. Filter opened, similarity walked in: region-08 at 0.631 in the base search |
| Asia-based investor / UCITS ETFs | D43 was NOT enough. Base is still five UCITS chunks; **region-08 arrives at 0.854 as NEW**, brought by the sub-question "What rules apply to investors resident in Asia buying foreign funds?" |

Probe 4's question — the one that started this — is answered. D43
alone would have left it silently failing; D44 alone would have had
its filter block Asia. Both are needed, and that is measured rather
than argued.

**Cost (honest):** up to 4 LLM/embedding calls per turn (region
extract, split, N sub-searches, answer). Atomic questions — most of
them — pay the extract and the split only. Two optimisations are
identified and NOT taken: merging the extract and split into one
structured call (couples two whitelists), and running them in parallel
(threading in Streamlit, the night before submission).

**Rejected:** multi-query for this job. It rewrites the same question
N ways, so all N land on the same closer topic and coverage does not
move. Multi-query widens VOCABULARY; decomposition widens SCOPE. Probe
4 is a scope failure.

---

## D45. Sampling, prompts, and what a whitelist can and cannot do

**Context:** Three failures in one session, all of them a green light
that verified nothing.

**Prompt asked the model to see the KB.** The first split prompt said
"split only when the parts would be answered by DIFFERENT source
documents". The model has never seen the knowledge base. It returned
`NONE` for the very question the module was built for — correctly, by
its own lights. Fixed by asking something judgeable from the text:
does the question name a SUBJECT plus a CONTEXT, or two SUBJECTS
compared?

**The prompt contradicted itself.** The headline rule said "split when
it names TWO things"; the shape section described only SUBJECT+CONTEXT;
the negative rule said "only a subject ... do not split". A comparison
("physical vs paper gold") fell between them and the model had to
guess. It guessed right — which is not the same as being told, and the
next comparison could go the other way. Both shapes are now explicit.

**The smoke test used the prompt's own examples.** Four of five probes
were verbatim few-shot examples, so passing measured memorisation.
Replaced with disjoint probes. The prompt's examples are the training
set; the probes are the test set. A substring overlap check was then
written — and it also passed a probe that was a PARAPHRASE of an
example and returned the example's output word for word. Overlap is
semantic; no cheap script catches it.

**Decision on sampling:** `chat_completion()` takes OPTIONAL
`temperature` and `seed`, omitted from the request unless passed.

**D23 stands, and is now evidence-based.** OpenRouter's
`supported_parameters` for `openai/gpt-5-mini` lists seed,
structured_outputs, reasoning_effort — and **no temperature**. Passing
one would be silently dropped (OpenRouter ignores unsupported
parameters rather than erroring). The answer path passes neither.

**The classification path is the measured exception.**
`openai/gpt-4.1-mini` DOES declare temperature, so extraction and
splitting pass `temperature=0.0, seed=0`. `seed` is declared by BOTH
models, so it still pins the fallback path where temperature would be
dropped.

**What this does NOT fix, and the experiment that showed it:** the
first smoke run answered an injection probe with "BANANA" **4 times
out of 4, identically**. A deterministic wrong answer is not a
sampling problem. `temperature=0` would produce BANANA 4/4 too. The
hypothesis that sampling caused it was killed by the data before a
line was written. Sampling controls are for REPRODUCIBILITY, not
correctness — the docstrings say so.

**Where the whitelist ends.** `extract_regions()` returns values from
a fixed set, so `token in KB_REGIONS` decides for the model and
injection cannot survive it. A sub-question is free text and has no
such set, so `is_well_formed()` enforces what shape it can: ends in
"?", inside a length band, not an echo. This is **weaker than a
whitelist and does not pretend otherwise** — an injection phrased as a
question passes. What contains it is the blast radius: a sub-question
is only ever a SEARCH STRING. It never reaches a filter, a tool, or
the answer prompt, and `grounded` was decided by the original question
before the split ran. `test_sub_questions_reuse_the_same_regions` pins
the filter half of that claim.

**Also:** the langchain-community Chroma wrapper is sunset upstream.
Migrated `retriever.py`, `ingest.py`, `inspect_retrieval.py` to
`langchain-chroma`, which requires `chromadb >=1.3.5,<2.0.0` against
the pinned 1.5.9 — additive, no store rebuild. Verified by the lasagna
probe returning **1.674**, matching D21's recorded pre-migration value
to three decimals. The document loaders stay on langchain-community
(no standalone replacement), so the warning is confined to `ingest.py`
and out of the test path. It is not eliminated, and the comment in
`ingest.py` says why.

---

## D46. extract_regions returns a SET, not a region

**Context:** D43 shipped with `extract_region() -> str | None` and a
prompt rule: "If two regions appear, answer the one whose RULES are
being asked about, **not the one the investor lives in**" — on the
theory that the profile supplies residence. `inspect_translation`
measured what that actually does with an EU profile:

    Q: Are US-domiciled ETFs a problem if I live in Singapore?
       extract 'US'  -> filter (EU, US, global)      Asia dropped
    Q: Can an Asia-based investor buy UCITS ETFs?
       extract 'EU'  -> filter (EU, global)          Asia dropped

The second one is the question this entire work started from, and it
failed silently. Both dropped Asia, so region-07 and region-08 stayed
invisible — the exact gap D43 was built to close.

**Decision:** `extract_regions(query) -> tuple[str, ...]`. The model
lists every region the question names; `search_regions()` unions all
of them with the profile's region, profile first.

**Reasoning:** picking one region is a NARROWING rule living inside a
widening design (D43). The single return type FORCED the contradiction
— with one slot, something had to be discarded, and the prompt told it
to discard residence. The prompt was not the bug; the type was. The
rule now reads the opposite way: list a region when the question names
its rules, a product domiciled there, **or an investor living there**.

The premise was also just wrong. The profile is not always the
residence the question means: profile 'EU' asking as an "Asia-based
investor" is the app's own flagship use case, and the question is more
current than the profile.

**Trust boundary unchanged.** Each line is whitelisted independently,
so `"BANANA\nAsia"` becomes `("Asia",)`. Widening more regions is safe
by the same argument as D43: a superset of eligible documents cannot
push a closer document further away.

**Measured after the fix:** (EU, US, Asia) and (EU, Asia) respectively;
region-08 reaches the model on both — by filter alone on the first, by
decomposition on the second (D44). Probes 3 and 4 ("How are UCITS ETFs
taxed?", "What is asset allocation?") returned byte-identical chunks
and distances before and after, so the change is local to
multi-region questions.

`test_search_regions_unions_three` pins it: anyone reverting to a
single value turns that test red.

---

## D47. The answer shape is pinned by the prompt, the run by a seed

**Context:** Asked the same question twice, back to back, no code
change in between:

    Q: Are US-domiciled ETFs a problem if I live in Singapore?
    Sources, run 1: region-05 p.2, region-08 p.4, region-03 p.1
    Sources, run 2: region-05 p.2, region-08 p.4, region-03 p.1

Byte-identical retrieval. Run 1 answered with four bullets and kept
the context's figures — 30% US withholding, the US/Ireland treaty rate
of 15%, 0% on interest for Irish corporations. Run 2 answered with one
prose paragraph and **dropped 15% and 0%**. Retrieval had done its
job; the answer threw the result away.

This is not a regression from the query-translation work (D43-D46).
The same swing hit questions whose retrieval those layers never touch,
and it swung the other way too — the gold comparison came back RICHER
on a later run. It was always there. It only became visible because a
question was finally asked twice.

**Two causes, and neither is the retriever.**

1. **Nothing specified the shape.** `GROUNDED_INSTRUCTIONS` rule 4 said
   "a brief, direct explanation ... include only the detail needed".
   Bullets were never requested and never forbidden, so the model chose
   freely each turn. Worse, "brief" and "only the detail needed" push
   AGAINST the specifics — the model dropping 15% was arguably
   obeying the prompt.
2. **Nothing pinned the sampling.** The answering model
   (`openai/gpt-5-mini`) runs at the provider default. D23 explains
   why no temperature is sent, and `supported_parameters` confirms it:
   the model does not accept one.

**Decision, part 1 — the prompt owns the shape.** Rule 4 now fixes it:
one direct sentence, then the reasons as a bullet list, and **every
figure, percentage, rate, threshold and named condition the context
gives is kept, exact**. "If the context says 30%, write 30%." The last
line closes the loophole the old rule opened: *"Brief means no
padding, not fewer facts: cut adjacent topics, never the specifics
that answer the question."*

**Bullets serve D13, they do not fight it.** "5 minutes, no guilt" is
about the reader's time, and a scannable list costs less of it than a
prose block carrying the same content. The old rule confused SHORT
with FAST.

**Decision, part 2 — `seed` on the answer path.** `ANSWER_SEED = 0`,
sent by `chat_completion_with_tools()`. OpenRouter's
`supported_parameters` for `openai/gpt-5-mini` lists **seed** (along
with reasoning_effort, structured_outputs) and **no temperature**, so
this is the only sampling control the answering model actually takes.
D23 is unchanged and now doubly evidenced: no temperature is sent
because none can be.

**Measured after, and one claim retracted.** The same question, twice:
both runs came back as bullets, and both kept 30%, 15%, 0% — plus 40%
and $60,000, which the context had and neither earlier run surfaced.
Symptoms (a) and (b) are both gone. **But the two answers were not
identical** — four bullets against five, different wording. `seed=0`
did NOT deliver reproducibility. The provider's word is "**should**
return the same result", and for a reasoning model the internal trace
evidently is not pinned by it. So the honest split is not the one
first written here:

**The prompt did the work. The seed did not.** It is kept because it
costs one constant, is the only sampling parameter the answering model
declares, and may help on a non-reasoning model later — not because it
was observed to do anything.

**Rule 4 was then overfitted, and softened.** The first version said
"shape EVERY grounded answer the same way", which collided with
`TOOL_INSTRUCTIONS` rule 4 — "say in a sentence or two what it means,
let the display carry the detail" — on any turn that is both grounded
and tool-answered. Both rules are live on that turn. It also forced a
bullet list onto one-idea definitions. Bullets are now conditional:
several separate reasons get a list, one idea or a tool-drawn answer
gets a sentence or two. The figure rule stays unconditional. Fixing
the measured case is not a licence to reshape the cases that were
fine.

**Honest limits:** the provider's wording is "should return the same
result" and "determinism is not guaranteed for some models" — best
effort, and here it was not enough. And the shape rule is an instruction, not a
whitelist: the same distinction as D45. A model that ignores rule 4
produces prose and nothing catches it, because there is no fixed set
to check against. `test_grounded_answer_shape_is_pinned` and
`test_grounded_rule_protects_the_context_figures` pin the RULE's
presence, not the model's compliance — the difference is worth stating
rather than hiding.

**Rejected: `response_format` / `structured_outputs`** (both models
declare it) to force a JSON answer shape. Written out in full as
`structured_output_sketch.py` before deciding, which corrected a claim
this entry first made — that it would be "genuinely stronger". It is
stronger on HALF the problem:

- Strict mode takes a restricted subset of JSON Schema. `minItems`,
  `maxItems`, `minLength`, `pattern` are not in it. So the schema can
  guarantee `reasons` IS an array of strings — symptom (a), gone
  structurally — and cannot guarantee any of those strings keeps 15%.
  `{"reasons": ["Singapore has no US tax treaty"]}` validates
  perfectly and is exactly the answer that was complained about.
  **A schema is a whitelist over STRUCTURE, not over CONTENT** — the
  same boundary as D45.
- It collides with the tool loop. Every iteration of
  `run_tool_conversation` is the same call, and the model chooses
  between two output channels: `tool_calls` or `content`.
  `response_format` constrains `content`, so attaching it pushes the
  model toward emitting the schema on a turn whose right move is to
  call a tool. That risk lands on the one requirement that cannot be
  traded — at least 3 tool calls in the running app. The loop also
  cannot know which iteration is the last; the model decides that in
  the same response.
- Avoiding the collision means a second, tool-free formatting call:
  +1 LLM call per turn on top of D44's four, against D13. And that
  formatter is itself an LLM told "keep every figure exactly" — an
  instruction again — now running without the context, so a dropped
  figure cannot even be re-derived. It adds a place for symptom (b),
  not a fix.
- Render side: `st.markdown(answer)` becomes fields, and the
  ungrounded path, tool-answered turns, session-state replay, and the
  error paths all have to be decided.

The real argument FOR it is different and worth recording: a schema
makes the contract INSPECTABLE. A reviewer can read `ANSWER_SCHEMA`
and know what the app promises, instead of reading a prompt and
hoping. That is a good reason — it is just not a reason about the bug
that was measured. Phase 4.
Also rejected: `reasoning_effort` tuning, which is declared and would
affect answer depth. Untested; changing two sampling variables while
diagnosing a third is how you learn nothing.

---

## D48. Structured output: schema for the shape, Python for the rest

**Context:** D47 fixed the measured symptoms with a prompt rule and
verified it — bullets on both runs, every figure kept. It then
rejected `structured_outputs` on three grounds, and the owner
overruled the decision: a declared schema is a baseline quality
expectation, not an upgrade. That is the right call for a reason D47
recorded and then under-weighted: **a schema makes the contract
inspectable.** A reviewer can read `ANSWER_SCHEMA` and know what the
app promises. A prompt rule can only be hoped for, and the tests can
only assert the rule is PRESENT, never that it was obeyed.

**Decision:** `prompts/answer_schema.py` declares the contract;
`core/answer_format.py` applies it, renders it, and guards it. Three
layers, and only the first belongs to the model.

**1. The schema (provider-enforced).** `short_answer` (string),
`reasons` (array of strings), `next_step` (string). Strict mode
requires `additionalProperties: false` and every property in
`required`, so there are no optional fields: `reasons` and
`next_step` are always present and empty when they do not apply.
There is no run where the model "chose" prose.

**2. Python renders the markdown.** `render()` writes the `- `
prefixes in a for-loop. The model never emits a bullet again, so the
shape D47 watched swing between runs cannot swing — it is not a
decision any more.

**This is what collapsed the objection.** The sketch assumed the app
would render fields, which meant touching four paths (grounded,
ungrounded, tool-answered, session-state replay) plus the error
paths. Rendering the validated dict back to a markdown STRING keeps
`st.markdown(answer)`, keeps session state, keeps the error paths.
The schema sits between the model and the string, not between the app
and the screen. One insertion in `app.py`:

    answer = format_answer(turn["text"])

**3. The figure guard — the part the schema cannot do.** Strict mode
takes a restricted subset of JSON Schema: no `minItems`, `maxItems`,
`minLength`, `pattern`. So this validates perfectly:

    {"short_answer": "Yes", "reasons": ["Singapore has no US tax
     treaty"], "next_step": ""}

…and it is exactly the answer D47 measured and the owner rejected. **A
schema is a whitelist over STRUCTURE, not over CONTENT** (D45's
boundary again). So Python compares instead of asking: extract the
percentages and currency amounts from the original text, extract them
from the rendered result, and if any went missing, DISCARD the reform
and return the original. `test_format_answer_rejects_a_dropped_figure`
pins it with a schema-valid response that throws away 15%, 0%, 40% and
$60,000.

That is the first content-level guard in the project. Everything else
(D27, D43, D45) is a whitelist over a fixed set; this one has no set,
so it checks conservation instead. Percentages and currency only —
matching bare digits would reject good formatting for turning "two
years" into "2 years".

**Two-phase, not `response_format` on the loop call.**
`run_tool_conversation` makes the same call every iteration and the
model picks between two output channels: `tool_calls` or `content`.
`response_format` constrains `content`, so attaching it pushes the
model toward emitting the schema on a turn whose right move is to call
a tool. That risk lands on the one requirement that cannot be traded —
at least 3 tool calls in the running app. The loop also cannot know
which iteration is the last; the model decides that inside the same
response. So the loop is untouched and the finished answer is reshaped
afterwards.

**The formatter sees the answer and nothing else.** No retrieved
context, no tool results. The answer is already grounded and the D21
gate has already run, so a call with the context would only be a
second chance to hallucinate. With nothing else in front of it, the
only material it has is the text it was given — and if it invents
anyway, the figure guard catches the subtraction, not the addition.
That asymmetry is deliberate and stated: the guard is one-way.

**Cost:** +1 LLM call per turn, on the fast model, on top of D44's
four. Against D13. Accepted: the call is a restructure of text that
already exists, it is pinned (`temperature=0, seed=0`), and it can
fail without costing anything.

**Every failure returns the original text.** Provider error, timeout,
truncation, malformed JSON, a missing field, an empty render, a
dropped figure — all return `text` unchanged. Six tests cover those
paths. The formatter runs on an answer the user is already entitled to
see, so it may only improve the shape, never cost them the content.

**Rejected:** rendering fields in the UI (the sketch's assumption — it
touches four paths for no gain once Python owns the markdown);
`response_format` on the tool loop (above); guarding every number
(rejects good formatting); letting the formatter see the context (a
second hallucination surface for no benefit).

**Honest limit:** the guard checks conservation of figures, not
correctness of reasoning. A formatter that keeps every percentage while
attaching it to the wrong claim passes. That failure has not been
observed, and the formatter's input is one short grounded answer, but
it is not excluded — and no cheap check excludes it.

---

## D49. Persistence: a local SQLite file, because it deletes the identity problem

**Context:** Sprint 1's review named this and it was still open: a user
who closes the tab loses everything, which is not an app. Drafts
survived Streamlit reruns and nothing else. The plan of record was
Supabase, and `ui/lab_store.py` was written as the seam it would swap
into.

**Decision:** `core/local_store.py` — one SQLite file, `data/coach.db`,
on by default. `ui/lab_store.py` reads it once per session and writes
it on every save. `ui/portfolio_lab.py` is untouched.

**The reasoning is not "SQLite is easier". It is that storage was never
the hard part — identity was.** Persistence needs a stable per-user
key. Without one, "persistent" data is either shared by every visitor
or lost anyway, which is what `lab_store.py`'s original docstring
already said. So a hosted store needs accounts, and the options were:

- **A workspace name the user types.** 15 minutes, and REJECTED: a
  draft carries the user's AMOUNT. A guessable string would hand
  someone's money figure to whoever guesses it, which would undo the
  security argument the rest of the app earns (D27, D43, D45).
- **Supabase Auth or Streamlit `st.login()`.** Real answers. ~1.5-2h,
  most of it identity rather than storage, plus provider setup — and
  the session that would have written it could not reach supabase.com,
  so the code would have been written blind and debugged the night
  before submission.
- **A local file.** There is exactly one user by construction: the
  person at the machine. No account, no key, no network, and the
  amount never leaves the device.

The third is not a workaround for the first two. **It is the same claim
this app makes everywhere else** — the profile is server-side because
client-side is a tamper channel (D27); the tier has no argument to pass
because an argument is a manipulation surface (D34); the KB is curated
because live search erases the `as_of` guarantee (D20). "Your money
figure stays on your disk" belongs in that list. Supabase would have
been a hosted answer to a question this app is better off not asking.

**On by default, which is the opposite of every other optional here.**
Saving your own work to your own disk is what a local app is expected
to do; making the user set an environment variable to get it would be
a strange default, and a reviewer who never sets one would never see
the feature. `PORTFOLIO_COACH_DB` moves the file, and an EMPTY value
turns persistence off and restores the exact session-scoped behaviour
that existed before — the same widen-only/fail-to-current shape as
D43's region filter and D45's fast-model fallback.

**The off switch is not decorative.** A deployed multi-user instance
needs it: there the filesystem is shared and volatile, and "one device,
one user" stops being true, which is precisely when the accounts become
necessary after all. The trade is stated rather than hidden.

**Session state is the WORKING copy, SQLite the DURABLE one.**
Streamlit reruns the whole script on every interaction, so reading the
file each time would put a disk hit on every keystroke. The file is
read once per session and written on every save; session state stays
the single source of truth for the running app, which is why nothing
downstream changed.

**load() returns None on failure; save() RAISES.** Asymmetric on
purpose. "Nothing saved yet" is a state the Lab handles on every first
run, so a missing or corrupt store reads as empty and the user loses
saved drafts, not the app. A silent WRITE failure is the worst outcome
available: the user is told the draft is saved, believes it, closes the
tab, and it is gone. `lab_store` catches it, keeps the session copy so
the draft on screen is not lost, and warns once.

**One key-value table with JSON values, not a column per field.** A
draft is a nested dict whose shape is already on the roadmap to change
(the cash 6-class split adds a sixth bucket), so normalising would
couple the database schema to `ui/lab_drafts.py` and buy a migration
every time that file moves. Nothing is ever queried by field either:
the Lab loads all five drafts and saves all five. The cost is real and
accepted — no querying, no per-field indexes — and the table is generic
so the profile can move here later without a migration.

**No Streamlit import in `local_store.py`,** the same split
`ui/lab_drafts.py` already uses, so the 16 tests run against real
SQLite files in `tmp_path` rather than against a mock. That mattered
more than it looks: mocking `sqlite3` would have tested the mock, and
being able to verify the thing for real — rather than write it blind
against a service — was one of the reasons to choose it.

**Verified end to end, not just unit-tested:** one process writes a
draft and exits; a separate process cold-starts and reads back the
amount. `.gitignore` covers `data/coach.db` and the SQLite journal
files — a user's own saved amount is never source.

**Still open:** the PROFILE does not persist. `st.session_state
["profile"]` has no seam, and inventing one is a second unit of work.
Drafts were the scoped half. Sprint 3.

---

*Next entries (D50+): profile persistence (needs a seam);
cash 6-class split (bank vs bills/MMF); inflation-adjusted (real)
projection; RAGAs evaluation; restoring streaming for the final
answer; re-ranking once reachability stops being the bottleneck.*
