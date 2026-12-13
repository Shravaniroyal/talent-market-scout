# Talent Market Scout: write-up

## Architecture
A LangGraph `StateGraph` over a typed state (`ScoutState`). Each field has one owner node; only `clarifications`, `extractions`
and `warnings` use an append reducer, because they are written from loops or parallel branches. Flow: `intake` (LLM triage into a
`ClarityCheck`) -> conditional edge -> `ask_user` (pause) -> back to `intake`, or `plan` -> `approve_plan` (optional pause) -> `fetch`
(model-driven tool loop over `search_jobs`) -> conditional edge -> `broaden` loop (max 2) or `prepare_analysis` -> parallel
`analyze_batch` via `Send` -> `compute_stats` (pure Python) -> `write_brief` (Pydantic structured output) -> `route_verify`: if any number in the prose is not in the computed facts, rewrite once with that feedback, then finish.
I split statistics from language on purpose: LLMs are unreliable at arithmetic over hundreds of rows, and the brief's claim is that every
number traces to real postings. The LLM extracts per-posting facts and writes prose; code computes and attaches counts and confidence.

## Human-in-the-loop
`ask_user` calls `interrupt({questions})`. The `MemorySaver` checkpoint stores the state under the `thread_id`; the caller resumes with
`Command(resume=answers)` on the same thread. On resume the node re-executes from its first line (so nothing with side effects precedes
`interrupt`), receives the answers, appends them to state, and control returns to `intake`, which re-evaluates clarity with the answers.
Two rounds maximum; a vague answer becomes a recorded assumption. A second, optional pause lets the user edit the plan before any API spend.

## Failure modes (honest)
- Adzuna descriptions are truncated, so skills are under-counted and biased toward what appears early in the text.
- Where few postings disclose pay (common in India) the salary band rests on a small, self-selected sample; it is tagged Low/Medium but still may not represent the market.
- Aggregator reposts and near-duplicates survive the heuristic dedupe, inflating counts and employer concentration.
- The title-token relevance filter can drop unusual titles and keep loosely related ones; the LLM relevance flag is a second pass, not ground truth.
- The hiring outlook is an LLM judgement from demand-side data only; there is no supply data, so "Hard to fill" is a hypothesis.
- No FX conversion: if the user asks for a currency different from the market's, I report local currency and warn.
- Sampling: Adzuna returns the newest postings first and I cap analysis at 600, so very large markets are sampled, not exhaustively counted.
- The grounding check verifies numbers, not meaning: a sentence can cite a correct number and still draw a weak conclusion.
- In-memory checkpointer: a restart loses paused runs (preferences persist in SQLite).
- Known issues in the saved samples: the Bangalore sample (generated before a prompt fix) shows an unhelpful suggested title ("Data Analyst Talent Market Analysis"), and the Austin sample lists "Oracle" and "Oracle Corporation" as separate employers (employer-name merging was added afterwards). I kept the original outputs unedited rather than hand-fixing them, because I was on a small free API quota.
- Quota: Adzuna's free test key allows about 25 calls, so I built a disk cache and a call budget, and tested the graph offline with a fake LLM and fake API (15 tests).

## What's next
Fetch full descriptions (or use a second source) for better skill extraction; semantic dedupe with embeddings; evals with a labelled set of
postings to measure relevance/skill-extraction precision; persistent SQLite/Postgres checkpointer + store; LangSmith tracing; a grounding
check that blocks (not just flags) ungrounded numbers; supply-side signals (e.g. candidate-pool proxies) to ground the outlook;
currency conversion with dated FX rates; a streaming UI showing node-by-node progress.
