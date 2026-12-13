"""Graph nodes + routing functions."""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import config, llm, stats as S
from .schemas import (BatchExtraction, BriefDraft, ClarityCheck, HiringOutlook, Insight, MarketBrief, QA,
                      Recommendations, RunNotes, SalaryBand, SearchPlan)
from .state import ScoutState
from .tools import search_jobs


# ============ Step 1-2: intake + clarify (human-in-the-loop) ============
INTAKE_SYS = """You triage hiring requests for a talent-market analyst.
Decide whether role AND location are specific enough to search a jobs board.
Ambiguous examples: "Engineer" (software? civil? mechanical?), "Texas" (whole state or one city?), "Manager", "Analyst".
If NOT clear, ask 1-3 short, targeted questions (never more). If the user already answered, use the answers;
if an answer is vague ("anything", "idk"), do NOT ask again - pick the most common interpretation and list it in assumptions.
If an answer CONTRADICTS the original request (e.g. a city that is not in the stated state or country), do not accept it
silently: ask one short follow-up that points out the mismatch (only if fewer than 2 rounds have been used).
Always fill role/location/country_code with your best normalised guess."""


def intake(state: ScoutState, *, store: BaseStore) -> dict:
    req, qa = state["request"], state.get("clarifications", [])
    rounds = state.get("clarify_rounds", 0)
    pref = None
    if store and state.get("user_id"):
        item = store.get(("prefs", state["user_id"]), "currency")
        pref = item.value.get("currency") if item else None
    prompt = (f"REQUEST: {json.dumps(req)}\nREMEMBERED CURRENCY PREFERENCE: {pref}\n"
              f"CLARIFICATIONS SO FAR: {json.dumps(qa)}\nROUNDS USED: {rounds}")
    res: ClarityCheck = llm.get_structured(ClarityCheck).invoke([SystemMessage(INTAKE_SYS), HumanMessage(prompt)])
    parsed = res.model_dump()
    assumptions = list(res.assumptions)
    clear = res.is_clear
    if not clear and rounds >= config.MAX_CLARIFY_ROUNDS:   # stop nagging: proceed on assumptions
        clear = True
        assumptions.append("Request stayed ambiguous after clarification; proceeded with best-guess interpretation.")
    # Deterministic precedence, not left to the LLM: explicit request > what the user said in this run > remembered preference
    parsed["currency"] = req.get("currency") or parsed.get("currency") or pref
    return {"parsed": parsed, "clear": clear, "questions": res.questions[:3], "assumptions": assumptions}


def route_clarity(state: ScoutState) -> str:
    """Decision 1: clear -> plan, else pause."""
    return "plan" if state["clear"] else "ask_user"


def ask_user(state: ScoutState) -> dict:
    """PAUSE. interrupt() saves state via the checkpointer; on Command(resume=...) this node re-runs from the top
    and interrupt() returns the user's answers. Nothing with side effects may sit above it."""
    qs = state["questions"]
    answer = interrupt({"type": "clarify", "questions": qs})
    if isinstance(answer, list):                      # one answer per question
        answers = (answer + [""] * len(qs))[: len(qs)]
    else:                                             # a single free-text reply covers all questions
        answers = [str(answer)] + ["(see previous answer)"] * (len(qs) - 1)
    return {"clarifications": [{"question": q, "answer": a} for q, a in zip(qs, answers)],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# ============ Step 3: plan, optional approval pause, fetch, broaden ============
PLAN_SYS = """Create a job-postings search plan for the parsed hiring request.
Give 3-6 realistic title variants (synonyms real employers use), 2-4 broader fallback titles, the API location string
('' for country-wide) and country code. Default max_days_old=30, target_postings=150, title_only=true."""


def plan(state: ScoutState, *, store: BaseStore) -> dict:
    p = state["parsed"]
    res: SearchPlan = llm.get_structured(SearchPlan).invoke(
        [SystemMessage(PLAN_SYS), HumanMessage(json.dumps(p))])
    if store and state.get("user_id") and p.get("currency"):
        store.put(("prefs", state["user_id"]), "currency", {"currency": p["currency"]})   # long-term memory
    return {"plan": res.model_dump(), "retries": 0}


def approve_plan(state: ScoutState) -> dict:
    """Optional 2nd pause: user approves or edits the plan (dict of overrides) before any API spend."""
    if not state.get("approve_plan"):
        return {}
    decision = interrupt({"type": "approve_plan", "plan": state["plan"]})
    if isinstance(decision, dict) and decision:
        new = SearchPlan(**{**state["plan"], **decision}).model_dump()
        return {"plan": new, "assumptions": state.get("assumptions", []) + ["Search plan edited by user."]}
    return {}


FETCH_SYS = """You collect job postings by calling the search_jobs tool. Follow the plan exactly:
one call per title variant (page 1), using the plan's where/country/max_days_old/distance_km/title_only.
If a variant's `total` exceeds what you fetched and we still need more postings, request page 2.
Stop calling tools once you have roughly the target number of postings. If a call returns ERROR, try the next variant."""


def _key(p: dict) -> str:
    norm = lambda s: re.sub(r"\W+", " ", (s or "").lower()).strip()
    # description prefix keeps genuinely separate openings at one employer, while collapsing reposts/syndicated copies
    return f"{norm(p['title'])}|{norm(p['company'])}|{norm(p['location'])}|{norm(p.get('description', ''))[:120]}"


def dedupe(postings: list[dict]) -> list[dict]:
    seen_id, seen_key, out = set(), set(), []
    for p in postings:
        if p["id"] in seen_id or _key(p) in seen_key:
            continue
        seen_id.add(p["id"]); seen_key.add(_key(p)); out.append(p)
    return out


def fetch(state: ScoutState) -> dict:
    """Model-driven tool-calling loop. Raw postings come back as ToolMessage artifacts (kept out of the LLM context)."""
    plan_ = state["plan"]
    model = llm.get_tool_model([search_jobs])
    msgs = [SystemMessage(FETCH_SYS), HumanMessage(json.dumps(plan_))]
    got, warnings, calls = list(state.get("postings", [])), [], 0
    for _ in range(config.MAX_TOOL_ROUNDS):
        ai = model.invoke(msgs)
        msgs.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            if calls >= config.MAX_TOOL_CALLS:
                msgs.append(ToolMessage("Tool budget exhausted.", tool_call_id=tc["id"]))
                continue
            calls += 1
            tm = search_jobs.invoke(tc)                      # -> ToolMessage with .artifact
            msgs.append(tm)
            art = tm.artifact or {}
            got.extend(art.get("postings", []))
            if art.get("error"):
                warnings.append(f"Jobs API error: {art['error']}")
        if len(dedupe(got)) >= plan_["target_postings"]:
            break
    got = dedupe(got)
    variants = plan_["title_variants"] + plan_.get("broader_title_variants", []) if state.get("retries", 0) else plan_["title_variants"]
    cand = sum(S.title_relevance(p["title"], variants) >= 0.5 for p in got)
    return {"postings": got, "candidate_count": cand, "warnings": warnings}


def route_after_fetch(state: ScoutState) -> str:
    """Decision 2: enough postings -> analyse; too few and retries left -> broaden; else continue and say so."""
    if state["candidate_count"] >= config.MIN_POSTINGS or state.get("retries", 0) >= config.MAX_RETRIES:
        return "prepare_analysis"
    return "broaden"


def broaden(state: ScoutState) -> dict:
    """Deterministic broadening so behaviour is predictable and explainable."""
    plan_, n = dict(state["plan"]), state.get("retries", 0) + 1
    notes = list(state.get("assumptions", []))
    if n == 1:
        plan_["max_days_old"] = max(plan_["max_days_old"] * 3, 90)
        plan_["distance_km"] = max(plan_.get("distance_km", 0), 50)
        plan_["title_only"] = False
        notes.append("Retry 1: widened date range to 90 days, +50km radius, searched keywords in full text.")
    else:
        plan_["title_variants"] = plan_["title_variants"] + plan_.get("broader_title_variants", [])
        plan_["where"] = ""
        notes.append("Retry 2: searched the whole country with broader titles (results may be less location-specific).")
    return {"plan": plan_, "retries": n, "assumptions": notes}


# ============ Step 4: analyse in parallel batches (Send API) ============
def prepare_analysis(state: ScoutState) -> dict:
    plan_ = state["plan"]
    variants = plan_["title_variants"] + plan_.get("broader_title_variants", [])
    cands = [p for p in state["postings"] if S.title_relevance(p["title"], variants) >= 0.5]
    cands.sort(key=lambda p: p.get("created", ""), reverse=True)
    warnings = []
    if len(cands) > config.MAX_ANALYSED:
        warnings.append(f"{len(cands)} candidate postings; analysed the newest {config.MAX_ANALYSED} (cost cap).")
        cands = cands[: config.MAX_ANALYSED]
    if state.get("candidate_count", 0) < config.MIN_POSTINGS:
        warnings.append(f"Only {state.get('candidate_count', 0)} relevant postings found after {state.get('retries', 0)} "
                        f"broadening retries; findings are directional.")
    return {"candidates": cands, "warnings": warnings}


def fan_out(state: ScoutState):
    cands = state["candidates"]
    if not cands:
        return "compute_stats"
    role = state["parsed"]["role"]
    return [Send("analyze_batch", {"role": role, "batch": cands[i: i + config.BATCH_SIZE]})
            for i in range(0, len(cands), config.BATCH_SIZE)]


EXTRACT_SYS = """For each posting decide if it is genuinely for the target role (relevant) and list the specific skills,
tools and technologies it names (short canonical names, e.g. 'PostgreSQL' not 'Postgres', no soft skills, no duplicates).
Return one item per posting id. Use only what the text says."""


def analyze_batch(payload: dict) -> dict:
    batch = payload["batch"]
    text = "\n\n".join(f"ID: {p['id']}\nTITLE: {p['title']}\nCOMPANY: {p['company']}\nTEXT: {p['description'][:900]}"
                       for p in batch)
    try:
        res: BatchExtraction = llm.get_structured(BatchExtraction, extract=True).invoke(
            [SystemMessage(EXTRACT_SYS), HumanMessage(f"TARGET ROLE: {payload['role']}\n\n{text}")])
        ids = {p["id"] for p in batch}
        return {"extractions": [i.model_dump() for i in res.items if i.id in ids]}
    except Exception as e:                           # one bad batch must not kill the run
        return {"extractions": [], "warnings": [f"Analysis batch of {len(batch)} postings failed: {e.__class__.__name__}"]}


def compute_stats(state: ScoutState) -> dict:
    country = state["plan"]["country"]
    st = S.compute_stats(state.get("postings", []), state.get("extractions", []), country,
                         state["parsed"].get("currency"))
    return {"stats": st}


# ============ Step 5: structured brief ============
BRIEF_SYS = """You are a talent-market analyst writing for a client. You are given FACTS computed from real postings.
Use ONLY numbers that appear in FACTS - never invent or recompute statistics. Be specific, no filler.
Hiring outlook rubric: Favourable = plenty of talent relative to demand, pay competitive;
Competitive = many employers chasing the same profile, pay/ad quality matter;
Hard to fill = scarce talent or high demand, expect long time-to-hire or premium pay.
Signals: posting volume, employer concentration, recency, pay level/disclosure. Keep the outlook reason to one line.
If evidence is thin say so in the summary.
Style: write for a client, one clear sentence per insight that says what it means, not just a metric.
suggested_title must be a realistic job-ad title such as 'Senior Data Analyst', never a report or market-analysis title.
Show fractions as percentages (0.207 -> about 21%). Show INR as lakh (1450000 -> INR 14.5 lakh); other currencies
with thousands separators. Never print raw decimals like 0.138.
If compensation.postings_with_salary is under 10, the summary must say pay evidence is thin and give that number."""


def _allowed_numbers(obj, acc=None) -> list[float]:
    """Every number in FACTS plus common restatements (45% for 0.45, 12 lakh / 1.2M / 1200k for 1,200,000)."""
    acc = [] if acc is None else acc
    if isinstance(obj, dict):
        for v in obj.values():
            _allowed_numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _allowed_numbers(v, acc)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        acc += [obj, obj * 100, obj / 1e3, obj / 1e5, obj / 1e6]
    return acc


def ungrounded_numbers(text: str, allowed: list[float]) -> list[str]:
    bad = []
    for tok in re.findall(r"(?<![A-Za-z\d,.])\d[\d,]*(?:\.\d+)?(?!\d)(?!\s?(?:th|st|nd|rd)\b)", text):
        try:
            x = float(tok.replace(",", "").rstrip("."))
        except ValueError:
            continue
        if x <= 12 and x == int(x):          # small counts ("top 3", "2-3 sentences") are not statistics
            continue
        if not any(abs(x - a) <= max(0.51, 0.01 * abs(a)) for a in allowed):
            bad.append(tok)
    return bad


def write_brief(state: ScoutState) -> dict:
    st, parsed = state["stats"], state["parsed"]
    n = st["demand"]["relevant_postings"]
    comp = st["compensation"]
    warnings: list[str] = []
    notes = RunNotes(
        questions_asked=[QA(**q) for q in state.get("clarifications", [])],
        postings_fetched=len(state.get("postings", [])), postings_analysed=n,
        retries_used=state.get("retries", 0), assumptions=state.get("assumptions", []), warnings=[])
    band = None
    if comp["postings_with_salary"] >= 5:
        band = SalaryBand(low=comp["p25"], median=comp["median"], high=comp["p75"], currency=comp["currency"],
                          based_on_postings=comp["postings_with_salary"])

    if n < 5:   # not enough evidence for an honest rating -> no LLM call
        brief = MarketBrief(
            role=parsed["role"], location=parsed["location"] or parsed["country_code"].upper(),
            summary=f"Only {n} relevant postings were found, which is too few for a reliable market read.",
            insights=[], recommendations=Recommendations(suggested_title=parsed["role"], salary_band=band, top_skills=[]),
            hiring_outlook=HiringOutlook(rating="Insufficient data", reason="Too few postings to rate difficulty."),
            run_notes=notes, stats=st)
        brief.run_notes.warnings = state.get("warnings", []) + ["Brief generated without LLM: insufficient data."]
        return {"brief": brief.model_dump()}

    facts_obj = {"role": parsed["role"], "location": parsed["location"] or parsed["country_code"],
                 "stats": {k: v for k, v in st.items() if k != "evidence"}, "retries_used": state.get("retries", 0)}
    facts = json.dumps(facts_obj, default=str)
    attempts = state.get("brief_attempts", 0)
    feedback = ""
    if state.get("grounding_issues"):          # self-correction pass: tell the model exactly what failed
        feedback = ("\nYOUR PREVIOUS DRAFT USED NUMBERS THAT ARE NOT IN FACTS: "
                    f"{state['grounding_issues']}. Rewrite using only numbers from FACTS.")
    try:
        d: BriefDraft = llm.get_structured(BriefDraft).invoke(
            [SystemMessage(BRIEF_SYS), HumanMessage(f"FACTS: {facts}{feedback}")])
    except Exception as e:
        warnings.append(f"LLM brief failed ({e.__class__.__name__}); used deterministic fallback text.")
        top = [s["skill"] for s in st["skills"][:6]]
        d = BriefDraft(summary=f"{n} relevant postings analysed for {parsed['role']}.", insights=[],
                       suggested_title=parsed["role"], top_skills_to_lead=top, outlook="Competitive",
                       outlook_reason="Default rating because the LLM step failed.")

    # Attach evidence counts + confidence in code, never trust the LLM for them.
    disclosure = comp["disclosure_rate"]
    per_dim = {"demand": (n, None), "skills": (n, None), "compensation": (comp["postings_with_salary"], disclosure)}
    insights = []
    for ins in d.insights:
        cnt, disc = per_dim.get(ins.dimension, (n, None))
        conf, why = S.confidence(cnt, disc)
        if ins.dimension == "skills" and conf == "High":     # Adzuna descriptions are truncated -> skills under-counted
            conf, why = "Medium", why + "; capped at Medium because Adzuna job descriptions are truncated"
        insights.append(Insight(dimension=ins.dimension, statement=ins.statement, postings_behind=cnt,
                                confidence=conf, confidence_reason=why))
    # Grounding check: flag any number in the prose that is not in FACTS
    allowed = _allowed_numbers(facts_obj)
    issues = []
    for text in [d.summary, d.outlook_reason] + [i.statement for i in d.insights]:
        issues += ungrounded_numbers(text, allowed)
    final = (not issues) or attempts + 1 >= 2
    if issues and final:
        warnings.append(f"Numbers not found in computed facts after self-check: {sorted(set(issues))}")
    valid_skills = {s["skill"] for s in st["skills"]}
    top_skills = [s for s in d.top_skills_to_lead if s in valid_skills] or [s["skill"] for s in st["skills"][:6]]

    brief = MarketBrief(
        role=parsed["role"], location=parsed["location"] or parsed["country_code"].upper(), summary=d.summary,
        insights=insights,
        recommendations=Recommendations(suggested_title=d.suggested_title, salary_band=band, top_skills=top_skills),
        hiring_outlook=HiringOutlook(rating=d.outlook, reason=d.outlook_reason),
        run_notes=notes, stats=st)
    brief.run_notes.warnings = state.get("warnings", []) + warnings
    return {"brief": brief.model_dump(), "grounding_issues": issues, "brief_attempts": attempts + 1}


def route_verify(state: ScoutState) -> str:
    """Decision 3 (self-check): ungrounded numbers in the prose -> rewrite once; otherwise finish."""
    return "write_brief" if state.get("grounding_issues") and state.get("brief_attempts", 0) < 2 else "__end__"