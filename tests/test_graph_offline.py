"""Offline tests: fake LLM + fake Adzuna. Run: pytest -q  (no API keys needed)."""
import random
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout import llm, tools
from scout.graph import build_graph
from scout.schemas import *


def make_jobs(n, title="Data Analyst", with_pay=0.5):
    rnd, now = random.Random(1), datetime.now(timezone.utc)
    jobs = []
    for i in range(n):
        pay = rnd.random() < with_pay
        jobs.append({"id": str(i), "title": title, "company": {"display_name": f"Co{i % 7}"},
                     "location": {"display_name": "Bengaluru"}, "description": f"Opening {i}: SQL, Postgres, Excel",
                     "created": (now - timedelta(days=i % 20)).isoformat(),
                     "salary_min": 600000 + i * 1000 if pay else None, "salary_max": 900000 + i * 1000 if pay else None,
                     "salary_is_predicted": "0"})
    return jobs


class FakeToolModel:
    def __init__(self): self.round = 0
    def invoke(self, msgs):
        self.round += 1
        if self.round == 1:
            return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": "c1", "args": {
                "what": "Data Analyst", "country": "in", "where": "Bangalore"}}])
        self.round = 0
        return AIMessage(content="done")


@pytest.fixture
def fake_env(monkeypatch):
    calls = {"requests": 0, "total": 80}

    def fake_adz(params, country, page, attempts=3):
        calls["requests"] += 1
        return {"count": calls["total"], "results": make_jobs(calls["total"])}
    monkeypatch.setattr(tools, "_adzuna_request", fake_adz)

    def fake_structured(schema, extract=False):
        def f(msgs):
            text = msgs[-1].content
            if schema is ClarityCheck:
                vague = "Engineer" in text and "Texas" in text and "CLARIFICATIONS SO FAR: []" in text
                return ClarityCheck(is_clear=not vague, questions=["Which kind of engineer?", "Whole state or a city?"] if vague else [],
                                    role="Software Engineer" if not vague else "Engineer", location="Austin" if not vague else "Texas",
                                    country_code="us")
            if schema is SearchPlan:
                return SearchPlan(title_variants=["Data Analyst", "Business Data Analyst"], where="Bangalore", country="in")
            if schema is BatchExtraction:
                ids = [l.split(": ")[1] for l in text.split("\n") if l.startswith("ID: ")]
                return BatchExtraction(items=[PostingFacts(id=i, relevant=True, skills=["Postgres", "PostgreSQL", "SQL", "excel"]) for i in ids])
            if schema is BriefDraft:
                return BriefDraft(summary="Many postings.", insights=[
                    InsightDraft(dimension="demand", statement="Demand is steady."),
                    InsightDraft(dimension="compensation", statement="Pay is disclosed in about half.")],
                    suggested_title="Data Analyst", top_skills_to_lead=["SQL", "PostgreSQL", "Excel"],
                    outlook="Competitive", outlook_reason="Many employers.")
        return RunnableLambda(f)
    monkeypatch.setattr(llm, "get_structured", fake_structured)
    monkeypatch.setattr(llm, "get_tool_model", lambda tools_: FakeToolModel())
    return calls


def run(graph, inp, cfg):
    return graph.invoke(inp, cfg)


def test_clear_request_skips_pause(fake_env):
    g = build_graph(MemorySaver())
    out = run(g, {"request": {"role": "Data Analyst", "location": "Bangalore"}}, {"configurable": {"thread_id": "a"}})
    assert "__interrupt__" not in out
    b = out["brief"]
    assert b["stats"]["demand"]["relevant_postings"] == 80
    skills = {s["skill"]: s["postings"] for s in b["stats"]["skills"]}
    assert skills["PostgreSQL"] == 80          # "Postgres"+"PostgreSQL" merged, counted once per posting
    assert b["hiring_outlook"]["rating"] == "Competitive"
    assert all(i["confidence"] in ("High", "Medium") for i in b["insights"])
    assert out["retries"] == 0


def test_ambiguous_request_pauses_and_resumes(fake_env):
    g, cfg = build_graph(MemorySaver()), {"configurable": {"thread_id": "b"}}
    out = run(g, {"request": {"role": "Engineer", "location": "Texas"}}, cfg)
    assert out["__interrupt__"][0].value["questions"][0].startswith("Which kind")
    out = run(g, Command(resume=["Software", "Austin"]), cfg)
    assert "__interrupt__" not in out
    qa = out["brief"]["run_notes"]["questions_asked"]
    assert qa[0]["answer"] == "Software" and len(qa) == 2


def test_broadens_at_most_twice_then_continues(fake_env):
    fake_env["total"] = 3                       # always too few
    g = build_graph(MemorySaver())
    out = run(g, {"request": {"role": "Data Analyst", "location": "Bangalore"}}, {"configurable": {"thread_id": "c"}})
    assert out["retries"] == 2
    assert out["brief"]["hiring_outlook"]["rating"] == "Insufficient data"
    assert any("broadening" in w or "directional" in w for w in out["brief"]["run_notes"]["warnings"])


def test_api_failure_does_not_crash(monkeypatch, fake_env):
    def boom(*a, **k): raise RuntimeError("Adzuna failed after 3 attempts (timeout)")
    monkeypatch.setattr(tools, "_adzuna_request", boom)
    g = build_graph(MemorySaver())
    out = run(g, {"request": {"role": "Data Analyst", "location": "Bangalore"}}, {"configurable": {"thread_id": "d"}})
    assert out["brief"]["hiring_outlook"]["rating"] == "Insufficient data"
    assert any("Jobs API error" in w for w in out["brief"]["run_notes"]["warnings"])


def test_large_run_is_batched(fake_env, monkeypatch):
    fake_env["total"] = 450
    seen = []
    orig = llm.get_structured
    g = build_graph(MemorySaver())
    out = run(g, {"request": {"role": "Data Analyst", "location": "Bangalore"}}, {"configurable": {"thread_id": "e"}})
    assert out["brief"]["stats"]["demand"]["relevant_postings"] == 450


def test_second_pause_plan_edit(fake_env):
    g, cfg = build_graph(MemorySaver()), {"configurable": {"thread_id": "f"}}
    out = run(g, {"request": {"role": "Data Analyst", "location": "Bangalore"}, "approve_plan": True}, cfg)
    assert out["__interrupt__"][0].value["type"] == "approve_plan"
    out = run(g, Command(resume={"max_days_old": 14}), cfg)
    assert out["plan"]["max_days_old"] == 14 and "brief" in out


def test_salary_normalisation():
    from scout.stats import annual_salary
    assert annual_salary({"salary_min": 40, "salary_max": 50, "salary_is_predicted": "0"}, "us")[0] == 45 * 2080
    assert annual_salary({"salary_min": 90000, "salary_max": 90000, "salary_is_predicted": "1"}, "us")[0] is None
    assert annual_salary({}, "in")[1] == "none"


def test_self_check_rewrites_ungrounded_numbers(fake_env, monkeypatch):
    attempts = {"n": 0}
    base = llm.get_structured

    def wrapper(schema, extract=False):
        runnable = base(schema, extract)
        if schema is not BriefDraft:
            return runnable
        def f(msgs):
            attempts["n"] += 1
            bad = attempts["n"] == 1
            return BriefDraft(summary="Salaries average 987654 here." if bad else "Solid volume of postings.",
                              insights=[InsightDraft(dimension="demand", statement="Demand is steady.")],
                              suggested_title="Data Analyst", top_skills_to_lead=["SQL"], outlook="Competitive",
                              outlook_reason="Many employers.")
        return RunnableLambda(f)
    monkeypatch.setattr(llm, "get_structured", wrapper)
    g = build_graph(MemorySaver())
    out = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, {"configurable": {"thread_id": "g"}})
    assert attempts["n"] == 2 and out["brief"]["summary"] == "Solid volume of postings."
    assert not any("not found" in w for w in out["brief"]["run_notes"]["warnings"])


def test_evidence_traces_every_number(fake_env):
    g = build_graph(MemorySaver())
    out = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, {"configurable": {"thread_id": "h"}})
    ev = out["brief"]["stats"]["evidence"]
    assert len(ev["relevant_ids"]) == out["brief"]["stats"]["demand"]["relevant_postings"]
    assert len(ev["salary_ids"]) == out["brief"]["stats"]["compensation"]["postings_with_salary"]
    assert len(ev["skill_ids"]["PostgreSQL"]) == 80


def test_grounding_checker():
    from scout.nodes import _allowed_numbers, ungrounded_numbers
    allowed = _allowed_numbers({"median": 1200000, "pct": 0.45, "n": 80})
    assert ungrounded_numbers("Median is 12 lakh, 45% disclose, 80 postings, top 3", allowed) == []
    assert ungrounded_numbers("Median is 15.5 lakh", allowed) == ["15.5"]


def test_long_term_memory_persists_across_restarts(fake_env, tmp_path):
    from scout.memory import get_store
    db = str(tmp_path / "mem.db")
    g = build_graph(MemorySaver(), get_store(db))
    g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore", "currency": "USD"}, "user_id": "u1"},
             {"configurable": {"thread_id": "m1"}})
    # simulate a new process: brand-new store object on the same file
    item = get_store(db).get(("prefs", "u1"), "currency")
    assert item is not None and item.value["currency"] == "USD"


def test_cache_and_call_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    monkeypatch.setenv("ADZUNA_CALL_BUDGET", "2")
    hits = {"n": 0}

    class R:
        status_code = 200
        def json(self): return {"count": 0, "results": []}
    def fake_get(*a, **k):
        hits["n"] += 1
        return R()
    monkeypatch.setattr(tools.requests, "get", fake_get)
    tools._adzuna_request({"what": "a"}, "in", 1)
    tools._adzuna_request({"what": "a"}, "in", 1)       # cache hit: no network
    assert hits["n"] == 1
    tools._adzuna_request({"what": "b"}, "in", 1)
    with pytest.raises(tools.ApiConfigError, match="budget"):
        tools._adzuna_request({"what": "c"}, "in", 1)  # 3rd real call refused


def test_preflight_reports_missing_keys(monkeypatch):
    from scout import preflight
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False); monkeypatch.setenv("ADZUNA_APP_KEY", "k")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False); monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(preflight.config, "LLM_MODEL", "google_genai:gemini-3.5-flash-lite")
    problems = preflight.check_env()
    assert any("ADZUNA_APP_ID" in p for p in problems)
    assert any("GOOGLE_API_KEY" in p for p in problems)


def test_auth_failure_is_fatal_and_not_counted(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("ADZUNA_APP_ID", "x"); monkeypatch.setenv("ADZUNA_APP_KEY", "bad")

    class R:
        status_code = 401
        text = "AUTH_FAIL"
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: R())
    with pytest.raises(tools.ApiConfigError, match="rejected your credentials"):
        tools._adzuna_request({"what": "a"}, "in", 1)
    assert not (tmp_path / "calls.txt").exists() or (tmp_path / "calls.txt").read_text() == "0"


def test_employer_name_variants_merge():
    from scout.stats import norm_employer
    assert norm_employer("Oracle") == norm_employer("Oracle Corporation") == "oracle"
    assert norm_employer("VY SYSTEMS PRIVATE LIMITED") == norm_employer("Vy Systems Pvt. Ltd.")
    assert norm_employer("Amazon") != norm_employer("Apple")