# Talent Market Scout Agent

A human-in-the-loop agent (LangGraph + LangChain) that turns a hiring request such as *"Data Analyst, Bangalore"* into an
evidence-backed market brief: demand, pay, in-demand skills, and a hiring-difficulty outlook. Every number in the brief is
computed in code from real Adzuna postings; the LLM only classifies postings and writes prose.

## Graph

```mermaid
graph TD;
  START --> intake
  intake -.clear?.-> plan
  intake -.ambiguous.-> ask_user["ask_user (interrupt)"]
  ask_user --> intake
  plan --> approve_plan["approve_plan (optional interrupt)"]
  approve_plan --> fetch["fetch (LLM + search_jobs tool)"]
  fetch -.enough?.-> prepare_analysis
  fetch -.too few, retries < 2.-> broaden --> fetch
  prepare_analysis -.Send per batch.-> analyze_batch --> compute_stats
  prepare_analysis -.no postings.-> compute_stats
  compute_stats --> write_brief
  write_brief -.ungrounded numbers, 1 rewrite.-> write_brief
  write_brief -.grounded.-> END
```

| Requirement | Where |
|---|---|
| `StateGraph` + typed state | `scout/state.py`, `scout/graph.py` |
| `interrupt()` / `Command(resume=)` / checkpointer | `ask_user`, `approve_plan` in `scout/nodes.py`; `MemorySaver` in `graph.py` |
| Conditional routing decisions | `route_clarity`, `route_after_fetch` (the two required) + `route_verify` (self-check, see below) |
| Tool calling (`@tool` bound to the model) | `scout/tools.py` (`search_jobs`), loop in `nodes.fetch` |
| Structured output via Pydantic | `scout/schemas.py`, `llm.get_structured` |
| Parallel batches (Send API) | `nodes.fan_out` -> `analyze_batch` |
| Retry / fallback model | `llm.get_structured` (`with_retry` + `with_fallbacks`) |
| Second pause (approve/edit plan) | `approve_plan` (`--approve-plan`, checkbox in UI) |
| Long-term memory (Store) | `SqliteStore` (`scout/memory.py`): remembers preferred currency per `--user`, persists across restarts |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add ADZUNA_APP_ID/KEY (free: developer.adzuna.com) and an LLM key
```

## Run

```bash
python run.py "Data Analyst" "Bangalore" --save samples/01_clear_data_analyst_bangalore
python run.py "Engineer" "Texas" --save samples/02_ambiguous_engineer_texas      # triggers the clarifying pause
python run.py "Data Analyst" "Bangalore" --approve-plan                          # second pause
streamlit run app.py                                                              # web UI that handles the pause
pytest -q                                                                         # offline tests, no API keys needed
```

## What makes the output trustworthy

- **Evidence trail:** `brief.json -> stats.evidence` lists the posting ids and URLs behind every statistic (relevant set,
  postings with pay, and each skill's postings). The UI has an evidence table; the Markdown lists sample sources.
- **Self-check loop in the graph:** after `write_brief`, `route_verify` checks every number in the prose against the computed
  FACTS (allowing restatements such as 45% for 0.45 or 12 lakh for 1,200,000). On a mismatch the brief is rewritten once with the
  offending numbers fed back; anything still ungrounded is disclosed in the run notes rather than hidden.
- **Honest uncertainty:** confidence tags are computed, thin data yields `Insufficient data`, and run notes state every assumption.

## Design decisions

- **Numbers come from code, prose from the LLM.** Medians, quartiles, disclosure rate, skill counts, employer counts are
  computed in `scout/stats.py`. The brief prompt may only use numbers in `FACTS`; a post-check flags any other number in the run notes.
- **Salary hygiene.** Adzuna's *predicted* salaries are ignored (not employer-disclosed). Hourly figures (US/UK/CA/AU midpoint
  below a threshold) are annualised at 2080 h. Implausible values and 3x-IQR outliers are dropped and counted. One currency/period per brief; no FX conversion.
- **Skills** are extracted per posting by the LLM, merged through an alias map (Postgres/PostgreSQL, K8s/Kubernetes...), and counted once per posting.
- **Confidence tags** (set in code, not by the LLM): High n >= 30, Medium n >= 10, Low below. Compensation insights drop one level
  if under 25% of postings disclose pay. Rationale: with n < 10 a single employer can swing any statistic.
- **Hiring outlook** is chosen by the LLM against a rubric using volume, employer concentration, recency and pay signals; below 5 relevant
  postings the agent returns `Insufficient data` instead of guessing (a deliberate deviation from the 3 labels).
- **Broadening** is deterministic: retry 1 widens dates/radius and switches from title-only to full text; retry 2 goes country-wide with broader titles. At most 2 retries.
- **Vague answers:** at most 2 clarification rounds, then the agent proceeds with a recorded assumption instead of looping.
- **Failures:** the tool never raises into the graph. It backs off on 429/5xx/timeouts, returns an error string the model can see, and the
  error lands in run notes. A failed analysis batch is skipped with a warning. If the brief LLM fails, a deterministic fallback brief is used.

## Known limitations

- Adzuna returns truncated descriptions (~500 chars), so skills lists under-count requirements that appear later in the full text.
- Salary disclosure is low in some markets (India especially); the brief then reports a low-confidence or no salary band.
- Adzuna coverage is not complete and mixes aggregator reposts; dedupe is heuristic (title + company + location + description prefix).
- Relevance uses a title-token heuristic for routing and the LLM for the final decision; unusual titles can be missed.
- `MemorySaver` is in-process: a restart loses *paused runs* (preferences persist via SQLite). Swap in `SqliteSaver`/Postgres for durable pauses.
- Hiring outlook is a judgement, not a measured time-to-hire; we have no supply-side (candidate) data.
