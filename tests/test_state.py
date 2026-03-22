from src.state import GraphState


def test_initial_state():
    state = GraphState(
        question="논문의 핵심 기여가 무엇인가?",
        original_question="논문의 핵심 기여가 무엇인가?",
        documents=[],
        answer=None,
        score=None,
        retry_count=0,
        arxiv_id="2005.11401",
    )
    assert state["question"] == "논문의 핵심 기여가 무엇인가?"
    assert state["retry_count"] == 0
    assert state["documents"] == []
    assert state["answer"] is None
    assert state["score"] is None


def test_state_fields():
    state = GraphState(
        question="q",
        original_question="orig",
        documents=["doc1"],
        answer="ans",
        score=0.8,
        retry_count=2,
        arxiv_id="1234.56789",
    )
    assert state["arxiv_id"] == "1234.56789"
    assert state["score"] == 0.8
    assert state["retry_count"] == 2
