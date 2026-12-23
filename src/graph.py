"""LangGraph orchestration: planner -> researcher -> synthesizer -> critic.

The critic can send the work back to the synthesizer exactly once when
it finds unsupported claims. After that the brief is final, with the
critic's verdicts attached, so an unsupported claim is never silently
kept in.
"""

from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import agents


class ResearchState(TypedDict, total=False):
    topic: str
    llm: object
    sub_questions: list
    sources: list
    tool_log: list
    brief: str
    claims: list
    verdicts: list
    flagged_claims: list
    needs_revision: bool
    supported_count: int
    unsupported_count: int
    iterations: int


def _route_after_critic(state):
    if state.get("needs_revision"):
        return "synthesizer"
    return END


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("planner", agents.planner_node)
    graph.add_node("researcher", agents.researcher_node)
    graph.add_node("synthesizer", agents.synthesizer_node)
    graph.add_node("critic", agents.critic_node)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "synthesizer")
    graph.add_edge("synthesizer", "critic")
    graph.add_conditional_edges("critic", _route_after_critic)
    return graph.compile()


def run(topic, llm):
    """Run the full pipeline for one topic. Returns the final state."""
    graph = build_graph()
    result = graph.invoke({"topic": topic, "llm": llm, "iterations": 0})
    return result
