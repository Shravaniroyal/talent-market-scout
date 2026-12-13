"""CLI: python run.py "Data Analyst" "Bangalore" [--approve-plan] [--save samples/clear_run]"""
import argparse, json, sys, uuid
from pathlib import Path

from scout import config  # noqa: F401  (loads .env first)
from scout.preflight import require_env

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout.graph import build_graph
from scout.memory import get_store
from scout.render import to_markdown
from scout.schemas import MarketBrief


def run(a):
    graph = build_graph(MemorySaver(), get_store())
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    req = {k: v for k, v in dict(role=a.role, location=a.location, seniority=a.seniority,
                                 remote=a.remote, currency=a.currency).items() if v}
    inp = {"request": req, "user_id": a.user, "approve_plan": a.approve_plan}
    asked = []
    while True:
        out = graph.invoke(inp, cfg)
        if "__interrupt__" not in out:
            break
        payload = out["__interrupt__"][0].value
        if payload["type"] == "clarify":
            answers = []
            for q in payload["questions"]:
                ans = input(f"\n? {q}\n> ")
                answers.append(ans); asked.append({"question": q, "answer": ans})
            inp = Command(resume=answers)
        else:
            print("\nProposed search plan:\n", json.dumps(payload["plan"], indent=2))
            raw = input("Press Enter to approve, or paste JSON overrides (e.g. {\"max_days_old\": 14}): ").strip()
            inp = Command(resume=json.loads(raw) if raw else {})
    brief = MarketBrief(**out["brief"])
    md = to_markdown(brief)
    print("\n" + md)
    if a.save:
        d = Path(a.save); d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (d / "brief.md").write_text(md, encoding="utf-8")
        (d / "questions.json").write_text(json.dumps(asked, indent=2), encoding="utf-8")
        print(f"Saved to {d}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role"); ap.add_argument("location", nargs="?", default="")
    ap.add_argument("--seniority"); ap.add_argument("--remote"); ap.add_argument("--currency")
    ap.add_argument("--approve-plan", action="store_true", help="second pause: review/edit the search plan")
    ap.add_argument("--save", help="folder to write brief.json, brief.md, questions.json")
    ap.add_argument("--user", default="default-user")
    ap.add_argument("--debug", action="store_true", help="show full tracebacks")
    a = ap.parse_args()
    require_env()
    try:
        run(a)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:                      # one readable line instead of a 60-line traceback
        if a.debug:
            raise
        print(f"\nRun failed: {e.__class__.__name__}: {str(e)[:400]}\n(use --debug for the full traceback)")
        sys.exit(1)


if __name__ == "__main__":
    main()