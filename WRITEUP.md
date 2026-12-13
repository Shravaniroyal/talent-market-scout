# Talent Market Scout: write-up

## Architecture
A LangGraph `StateGraph` over a typed state (`ScoutState`). Flow: `intake` (LLM triage into a `ClarityCheck`) -> **decision 1** -> `ask_user`
(pause, loops back to `intake`) or `plan` -> `approve_plan` (optional second pause) -> `fetch` (the model calls the `search_jobs` tool; raw
postings come back as tool artifacts, outside the LLM context) -> **decision 2** -> `broaden` (max 2 retries) or `prepare_analysis` -> parallel
`analyze_batch` via `Send` (batches of 40) -> `compute_stats` (pure Python) -> `write_brief` (Pydantic structured output) -> **decision 3**
(`route_verify`): if any number in the prose is not in the computed facts, rewrite once with that feedback, then finish.
Each state field has one owner node. Only `clarifications`, `extractions` and `warnings` use an append reducer, because loops or parallel
branches write to them. I split numbers from language on purpose: all statistics (medians, quartiles, pay-disclosure rate, skill counts counted
once per posting with variants merged, employers) are computed in code, and the brief carries posting ids and links for each one
(`stats.evidence`). The LLM only extracts per-posting facts and writes prose. Confidence tags are set in code: High needs 30+ postings, Medium 10+,
Low below; compensation drops one level if under 25% of postings disclose pay; skills are capped at Medium because descriptions are truncated.
With under 5 relevant postings the outlook is "Insufficient data" (a deliberate fourth label) instead of a guess.

## Human-in-the-loop
`ask_user` calls `interrupt({questions})`. The `MemorySaver` checkpoint stores state under the `thread_id`; the caller resumes with
`Command(resume=answers)` on the same thread. On resume the node re-executes from its first line (so nothing with side effects sits above
`interrupt`), receives the answers, appends them to state, and control returns to `intake`, which re-checks clarity. At most 2 rounds; a vague
answer becomes a recorded assumption, and an answer that contradicts the request (e.g. a city outside the stated state) triggers a follow-up.
The optional second pause lets the user edit the search plan before any API call. Both pauses work in the CLI and the Streamlit UI.

## Failure handling
The jobs tool never raises on transient errors (backoff on 429/5xx/timeouts, error returned to the model and logged in run notes); bad credentials
and an exhausted call budget stop the run with a clear message. Searches are cached for 24 h and a call budget protects a small API quota.
A failed analysis batch is skipped with a warning; if the brief LLM fails, a deterministic fallback brief is produced. Structured calls retry,
then fall back to a second model. Long-term memory (a SQLite `Store`) remembers the preferred currency across runs. 15 offline tests use a fake
LLM and fake jobs API to cover pause/resume, retry limits, API failures, batching, the self-check and employer-name merging.

## Failure modes (honest)
- Adzuna truncates descriptions, so skills are under-counted (SQL appeared in only 5 of 41 Bangalore postings) and can be noisy on 2-5 postings.
- I fetch newest-first, so "posted in the last 7 days" describes my sample, not the whole market.
- Pay is rarely disclosed in India (3 of 41 in my Bangalore run), so salary figures there rest on a tiny self-selected sample.
- Dedupe and relevance are heuristic; reposts survive, and the title filter can miss unusual titles. Employer-name merging ("Oracle" vs "Oracle Corporation") was added after the Austin sample, which still shows both.
- The Bangalore sample was generated before a prompt fix and has a poor suggested title ("Data Analyst Talent Market Analysis"). I kept both samples unedited.
- The hiring outlook is an LLM judgement from demand-side data only; there is no supply data. The grounding check verifies numbers, not meaning.
- No currency conversion; contradictory clarification answers are only partly caught.
- Tested end to end with Google Gemini only. Adzuna's free key allows about 25 calls, so I have two real runs and tested the rest offline.
- `MemorySaver` is in-process: a restart loses paused runs (preferences persist).

## What's next
Fetch full descriptions for better skill extraction; use Adzuna's total match count for demand instead of a sample; semantic dedupe; an evaluation set
of labelled postings to measure relevance and skill-extraction precision; a durable checkpointer; tracing; a grounding check that blocks rather than
flags; supply-side signals for the outlook; dated FX conversion.