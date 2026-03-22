"""LangGraph Self-RAG용 그래프 상태 정의."""
from typing import TypedDict


class GraphState(TypedDict):
    question: str
    original_question: str
    documents: list[str]
    answer: str | None
    score: float | None
    retry_count: int
    arxiv_id: str
