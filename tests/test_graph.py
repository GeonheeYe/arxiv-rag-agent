from src.graph import after_retrieve, build_graph, should_retry


def test_should_retry_when_low_score():
    state = {"score": 0.4, "retry_count": 0}
    assert should_retry(state) == "rewrite"


def test_should_end_when_high_score():
    state = {"score": 0.8, "retry_count": 0}
    assert should_retry(state) == "end"


def test_should_end_when_max_retries():
    state = {"score": 0.3, "retry_count": 3}
    assert should_retry(state) == "end"


def test_should_end_when_score_none_and_max_retries():
    state = {"score": None, "retry_count": 3}
    assert should_retry(state) == "end"


def test_should_retry_when_score_none():
    state = {"score": None, "retry_count": 0}
    assert should_retry(state) == "rewrite"


def test_graph_builds_without_error():
    graph = build_graph()
    assert graph is not None


def test_after_retrieve_no_context_when_empty():
    state = {
        "question": "q",
        "original_question": "q",
        "documents": [],
        "answer": None,
        "score": None,
        "retry_count": 0,
        "arxiv_id": "",
    }
    assert after_retrieve(state) == "no_context"


def test_after_retrieve_generate_when_docs():
    state = {
        "question": "q",
        "original_question": "q",
        "documents": ["chunk"],
        "answer": None,
        "score": None,
        "retry_count": 0,
        "arxiv_id": "",
    }
    assert after_retrieve(state) == "generate"
