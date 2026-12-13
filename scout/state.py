from operator import add
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    """Graph state. Every field has one owner node (in brackets)."""
    request: dict                                   # [input] role, location, seniority, remote, currency
    user_id: str                                    # [input] key for long-term memory (Store)
    approve_plan: bool                              # [input] enable the 2nd pause
    parsed: dict                                    # [intake] normalised request (ClarityCheck)
    clear: bool                                     # [intake] routing flag: clarify or skip
    questions: list[str]                            # [intake] questions to show at the pause
    clarifications: Annotated[list[dict], add]      # [ask_user] {question, answer}; reducer appends
    clarify_rounds: int                             # [ask_user] loop guard
    assumptions: list[str]                          # [intake/broaden] shown in run notes
    plan: dict                                      # [plan/broaden] SearchPlan
    postings: list[dict]                            # [fetch] deduped raw postings
    candidate_count: int                            # [fetch] title-relevant postings (routing flag)
    retries: int                                    # [broaden] broadening attempts used
    candidates: list[dict]                          # [prepare_analysis] postings sent to the LLM
    extractions: Annotated[list[dict], add]         # [analyze_batch] parallel fan-in via reducer
    stats: dict                                     # [compute_stats] deterministic numbers
    warnings: Annotated[list[str], add]             # [any] API errors, truncation, grounding issues
    brief: dict                                     # [write_brief] final MarketBrief
    grounding_issues: list[str]                     # [write_brief] numbers in prose not found in FACTS
    brief_attempts: int                             # [write_brief] self-check loop guard (max 2)
