"""LangGraph Self-RAG 그래프: retrieve → generate → evaluate → (rewrite 반복 또는 종료)."""
from langgraph.graph import StateGraph, END

from src.state import GraphState
from src.nodes import retrieve, generate, evaluate, rewrite_query, no_context

MAX_RETRIES = 3
SCORE_THRESHOLD = 0.7


def should_retry(state: GraphState) -> str:
    """품질 평가 후 재시도 여부: rewrite 또는 end."""
    if state["retry_count"] >= MAX_RETRIES:
        return "end"
    if state["score"] is not None and state["score"] >= SCORE_THRESHOLD:
        return "end"
    return "rewrite"


def after_retrieve(state: GraphState) -> str:
    """검색 결과 없으면 LLM 루프 생략."""
    if not state["documents"]:
        return "no_context"
    return "generate"


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("retrieve", retrieve)
    graph.add_node("no_context", no_context)
    graph.add_node("generate", generate)
    graph.add_node("evaluate", evaluate)
    graph.add_node("rewrite", rewrite_query)

    graph.set_entry_point("retrieve")
    graph.add_conditional_edges(
        "retrieve",
        after_retrieve,
        {"no_context": "no_context", "generate": "generate"},
    )
    graph.add_edge("no_context", END)
    graph.add_edge("generate", "evaluate")
    graph.add_conditional_edges("evaluate", should_retry, {"rewrite": "rewrite", "end": END})
    graph.add_edge("rewrite", "retrieve")

    return graph.compile()


_app = None


def get_app():
    global _app
    if _app is None:
        _app = build_graph()
    return _app
