"""
graph.py - The LangGraph Agent Graph
Demonstrates: Orchestration — this file IS the orchestrator
"""

from langgraph.graph import StateGraph, START, END
from state import AgentState
from nodes import (
    check_memory_node,
    wikipedia_node,
    summarize_node,
    news_node,
    save_memory_node,
    format_output_node,
)
from logger import get_logger

logger = get_logger("Graph")


# ── Conditional edge functions ───────────────────────────────────────────────
# These return the name of the NEXT node to go to, based on current state.

def after_memory_check(state: AgentState) -> str:
    """If memory returned a result, jump straight to output. Otherwise proceed."""
    if state.get("final_output"):
        logger.info("Edge decision: memory HIT → jumping to format_output")
        return "format_output"
    logger.info("Edge decision: memory MISS → going to wikipedia")
    return "wikipedia"


def after_wikipedia(state: AgentState) -> str:
    """If Wikipedia failed, jump to output (which handles the error). Otherwise proceed."""
    if state.get("error"):
        logger.info("Edge decision: wikipedia error → jumping to format_output")
        return "format_output"
    logger.info("Edge decision: wikipedia ok → going to summarize")
    return "summarize"


# ── Build the graph ──────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Construct and compile the LangGraph agent graph.
    Call this once at startup — then invoke the returned graph for each query.
    """
    logger.info("Building LangGraph agent graph...")

    # 1. Create a graph that uses AgentState as its shared state
    graph = StateGraph(AgentState)

    # 2. Register each node (name → function)
    graph.add_node("check_memory",  check_memory_node)
    graph.add_node("wikipedia",     wikipedia_node)
    graph.add_node("summarize",     summarize_node)
    graph.add_node("news",          news_node)
    graph.add_node("save_memory",   save_memory_node)
    graph.add_node("format_output", format_output_node)

    # 3. Set the entry point
    graph.add_edge(START, "check_memory")

    # 4. Conditional edge after memory check
    graph.add_conditional_edges(
        "check_memory",
        after_memory_check,
        {
            "format_output": "format_output",
            "wikipedia":     "wikipedia",
        }
    )

    # 5. Conditional edge after Wikipedia
    graph.add_conditional_edges(
        "wikipedia",
        after_wikipedia,
        {
            "format_output": "format_output",
            "summarize":     "summarize",
        }
    )

    # 6. Linear edges for the happy path
    graph.add_edge("summarize",     "news")
    graph.add_edge("news",          "save_memory")
    graph.add_edge("save_memory",   "format_output")
    graph.add_edge("format_output", END)

    # 7. Compile — this validates the graph and returns a runnable
    compiled = graph.compile()
    logger.info("Graph compiled successfully")
    return compiled