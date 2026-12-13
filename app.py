"""Web UI that handles the pause, streams node progress and shows evidence. Run: streamlit run app.py"""
import json, os, uuid
from pathlib import Path

import streamlit as st

# Hosting (Streamlit Cloud): expose secrets as environment variables BEFORE the scout package reads its config.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout import config  # noqa: F401  (loads .env first when running locally)
from scout.graph import build_graph
from scout.memory import get_store
from scout.preflight import check_env
from scout.render import to_markdown
from scout.schemas import MarketBrief

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
st.title("🔎 Talent Market Scout")
st.caption("Human-in-the-loop LangGraph agent · every number traces to real postings")

EXAMPLE = Path(__file__).parent / "samples" / "02_ambiguous_engineer_texas" / "brief.json"
PASSCODE = os.getenv("APP_PASSCODE", "").strip()      # optional: protects live runs (and the API quota) on a public link

STEPS = {"intake": "Understanding the request", "ask_user": "Waiting for your answers", "plan": "Planning the search",
         "approve_plan": "Plan review", "fetch": "Fetching live postings (tool calls)", "broaden": "Too few postings, broadening search",
         "prepare_analysis": "Filtering and batching", "analyze_batch": "Analysing a batch (parallel)",
         "compute_stats": "Computing statistics", "write_brief": "Writing and self-checking the brief"}


@st.cache_resource
def get_graph():                 # one MemorySaver shared across reruns so paused threads can resume
    return build_graph(MemorySaver(), get_store())


graph, ss = get_graph(), st.session_state
ss.setdefault("thread", str(uuid.uuid4())); ss.setdefault("pending", None); ss.setdefault("brief", None)
ss.setdefault("trace", []); ss.setdefault("authed", False)
cfg = {"configurable": {"thread_id": ss.thread}}

with st.sidebar:
    st.subheader("Agent graph")
    st.code(graph.get_graph().draw_mermaid(), language="text")
    st.subheader("Run trace")
    for t in ss.trace:
        st.write("•", t)


def advance(inp):
    box = st.status("Agent working...", expanded=True)
    interrupted = None
    for chunk in graph.stream(inp, cfg, stream_mode="updates"):
        for node, upd in chunk.items():
            if node == "__interrupt__":
                interrupted = upd[0].value
                continue
            msg = STEPS.get(node, node)
            if node == "fetch" and upd:
                msg += f" - {len(upd.get('postings', []))} unique postings"
            ss.trace.append(msg); box.write(msg)
    box.update(label="Paused for your input" if interrupted else "Done", state="complete")
    ss.pending = interrupted
    ss.brief = None if interrupted else graph.get_state(cfg).values.get("brief")


def live_form():
    with st.form("req"):
        role = st.text_input("Role", placeholder="Data Analyst")
        loc = st.text_input("Location", placeholder="Bangalore")
        c1, c2 = st.columns(2)
        seniority = c1.text_input("Seniority (optional)"); currency = c2.text_input("Currency (optional)")
        approve = st.checkbox("Let me review the search plan before fetching")
        if st.form_submit_button("Run") and role:
            ss.trace = []
            req = {k: v for k, v in dict(role=role, location=loc, seniority=seniority, currency=currency).items() if v}
            advance({"request": req, "user_id": "web-user", "approve_plan": approve})
            st.rerun()


if ss.pending is None and ss.brief is None:
    live, example = st.tabs(["Run a live search", "See an example (no API calls)"])
    with example:
        st.write("A saved real run: the request 'Engineer, Texas' was ambiguous, so the agent asked what kind of engineer "
                 "and which city, and the answers were Software Engineer and Austin.")
        if EXAMPLE.exists() and st.button("Load the example brief"):
            ss.brief = json.loads(EXAMPLE.read_text(encoding="utf-8")); st.rerun()
    with live:
        problems = check_env()
        if problems:
            st.error("Live runs are not configured:\n\n" + "\n".join(f"- {p}" for p in problems))
        elif PASSCODE and not ss.authed:
            st.info("Live searches use a small API quota, so they need an access code.")
            with st.form("auth"):
                code = st.text_input("Access code", type="password")
                if st.form_submit_button("Unlock"):
                    if code == PASSCODE:
                        ss.authed = True; st.rerun()
                    else:
                        st.error("Wrong code.")
        else:
            live_form()

elif ss.pending and ss.pending["type"] == "clarify":
    st.info("The request is ambiguous. A few quick questions before I spend any API calls:")
    with st.form("clarify"):
        answers = [st.text_input(q) for q in ss.pending["questions"]]
        if st.form_submit_button("Continue"):
            advance(Command(resume=answers)); st.rerun()

elif ss.pending and ss.pending["type"] == "approve_plan":
    st.info("Review the search plan. Edit the JSON or approve as is.")
    with st.form("plan"):
        txt = st.text_area("Plan", json.dumps(ss.pending["plan"], indent=2), height=320)
        if st.form_submit_button("Approve & fetch"):
            advance(Command(resume=json.loads(txt))); st.rerun()

elif ss.brief:
    b = MarketBrief(**ss.brief)
    o, comp, ev = b.hiring_outlook, b.stats["compensation"], b.stats["evidence"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Relevant postings", b.stats["demand"]["relevant_postings"])
    m2.metric("Median pay", f"{comp['currency']} {comp['median']:,}" if comp["median"] else "n/a",
              help=f"{comp['postings_with_salary']} postings disclose pay ({comp['disclosure_rate']:.0%})")
    m3.metric("Distinct employers", b.stats["demand"]["distinct_employers"])
    m4.metric("Hiring outlook", o.rating, help=o.reason)

    left, right = st.columns(2)
    with left:
        st.subheader("Top skills (postings mentioning)")
        if b.stats["skills"]:
            st.bar_chart(pd.DataFrame(b.stats["skills"]).set_index("skill")["postings"])
    with right:
        st.subheader("Top employers")
        if b.stats["demand"]["top_employers"]:
            st.bar_chart(pd.DataFrame(b.stats["demand"]["top_employers"]).set_index("employer")["postings"])

    st.markdown(to_markdown(b))
    with st.expander("Evidence: browse the source postings behind the numbers"):
        rows = [{"id": i, **ev["sources"][i], "has_pay": i in set(ev["salary_ids"])} for i in ev["relevant_ids"]]
        st.dataframe(pd.DataFrame(rows), width="stretch",
                     column_config={"url": st.column_config.LinkColumn("posting")})
    st.download_button("Download JSON", b.model_dump_json(indent=2), "brief.json")
    st.download_button("Download Markdown", to_markdown(b), "brief.md")
    if st.button("New request"):
        ss.thread, ss.pending, ss.brief = str(uuid.uuid4()), None, None; st.rerun()