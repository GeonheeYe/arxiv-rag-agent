from unittest.mock import patch, MagicMock
from src.state import GraphState
from src.nodes import retrieve, generate, evaluate, rewrite_query


def _make_state(**kwargs) -> GraphState:
    defaults = dict(
        question="RAG가 무엇인가?",
        original_question="RAG가 무엇인가?",
        documents=[],
        answer=None,
        score=None,
        retry_count=0,
        arxiv_id="2005.11401",
    )
    return {**defaults, **kwargs}


def test_retrieve_adds_documents():
    with patch("src.nodes._search") as mock:
        mock.return_value = ["문서1", "문서2", "문서3"]
        result = retrieve(_make_state(arxiv_id=""))
    assert len(result["documents"]) == 3
    mock.assert_called_once_with("RAG가 무엇인가?", arxiv_id_token=None)


def test_retrieve_passes_normalized_arxiv_token():
    with patch("src.nodes._search") as mock:
        mock.return_value = []
        retrieve(_make_state(arxiv_id="2005.11401"))
    mock.assert_called_once_with("RAG가 무엇인가?", arxiv_id_token="2005.11401")


def test_no_context_sets_answer_and_score():
    from src.nodes import no_context

    s = _make_state(documents=[], answer=None, score=None)
    out = no_context(s)
    assert out["answer"]
    assert "인덱스" in out["answer"]
    assert out["score"] == 0.0


def test_generate_sets_answer():
    fake_response = MagicMock()
    fake_response.content = "RAG는 검색 증강 생성입니다."

    with patch("src.nodes._llm") as mock_llm:
        mock_llm.invoke.return_value = fake_response
        result = generate(_make_state(documents=["관련 문서 내용"]))

    assert result["answer"] == "RAG는 검색 증강 생성입니다."


def test_evaluate_high_score():
    with patch("src.nodes._score_answer") as mock:
        mock.return_value = 0.9
        result = evaluate(_make_state(answer="좋은 답변", documents=["관련 문서"]))
    assert result["score"] == 0.9


def test_evaluate_low_score():
    with patch("src.nodes._score_answer") as mock:
        mock.return_value = 0.3
        result = evaluate(_make_state(answer="나쁜 답변", documents=["무관한 문서"]))
    assert result["score"] == 0.3


def test_rewrite_increments_retry():
    with patch("src.nodes._rewrite") as mock:
        mock.return_value = "재작성된 질문"
        result = rewrite_query(_make_state(retry_count=1))
    assert result["retry_count"] == 2
    assert result["question"] == "재작성된 질문"
    assert result["original_question"] == "RAG가 무엇인가?"  # 원본 보존


def test_rewrite_preserves_other_fields():
    with patch("src.nodes._rewrite") as mock:
        mock.return_value = "새 질문"
        result = rewrite_query(_make_state(documents=["doc1"], answer="ans"))
    assert result["documents"] == ["doc1"]
    assert result["answer"] == "ans"
