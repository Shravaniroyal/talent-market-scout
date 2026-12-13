from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes as N
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    for name, fn in [("intake", N.intake), ("ask_user", N.ask_user), ("plan", N.plan),
                     ("approve_plan", N.approve_plan), ("fetch", N.fetch), ("broaden", N.broaden),
                     ("prepare_analysis", N.prepare_analysis), ("analyze_batch", N.analyze_batch),
                     ("compute_stats", N.compute_stats), ("write_brief", N.write_brief)]:
        g.add_node(name, fn)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", N.route_clarity, {"plan": "plan", "ask_user": "ask_user"})   # decision 1
    g.add_edge("ask_user", "intake")                                   # resume -> re-check with the answers
    g.add_edge("plan", "approve_plan")
    g.add_edge("approve_plan", "fetch")
    g.add_conditional_edges("fetch", N.route_after_fetch,                                           # decision 2
                            {"broaden": "broaden", "prepare_analysis": "prepare_analysis"})
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("prepare_analysis", N.fan_out, ["analyze_batch", "compute_stats"])      # Send fan-out
    g.add_edge("analyze_batch", "compute_stats")
    g.add_edge("compute_stats", "write_brief")
    g.add_conditional_edges("write_brief", N.route_verify, {"write_brief": "write_brief", "__end__": END})  # decision 3
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
