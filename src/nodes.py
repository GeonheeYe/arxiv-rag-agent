"""LangGraph Self-RAG 노드: retrieve → generate → evaluate, rewrite(조건)."""
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from src.state import GraphState
from src.providers import get_llm, get_embeddings

load_dotenv()

_CHROMA_PATH = Path("chroma_db")
_llm = get_llm()
_embeddings = get_embeddings()

# 검색 결과 없을 때 LLM 루프 생략 시 사용 (graph no_context)
NO_CONTEXT_ANSWER = (
    "인덱스에서 관련 논문 청크를 찾지 못했습니다. "
    "/ingest 로 해당 PDF를 먼저 적재했는지, arxiv_id가 맞는지 확인하세요. "
    "(구버전으로 적재된 청크는 metadata.arxiv_id가 없을 수 있어 다시 ingest가 필요할 수 있습니다.)"
)


def _search(query: str, k: int = 5, arxiv_id_token: str | None = None) -> list[str]:
    """ChromaDB에서 유사 청크 검색. arxiv_id_token이 있으면 metadata.arxiv_id가 일치하는 문서만."""
    vectorstore = Chroma(persist_directory=str(_CHROMA_PATH), embedding_function=_embeddings)
    where = None
    if arxiv_id_token:
        where = {"arxiv_id": arxiv_id_token}
    docs = vectorstore.similarity_search(query, k=k, filter=where)
    return [d.page_content for d in docs]


def _score_answer(question: str, answer: str, documents: list[str]) -> float:
    """답변 품질 평가. 0.0~1.0 반환."""
    context = "\n".join(documents[:3])
    prompt = ChatPromptTemplate.from_template("""
다음 질문에 대한 답변을 0.0~1.0 사이 숫자로만 평가하라.
0.7 이상이면 충분한 답변이다.

질문: {question}
컨텍스트: {context}
답변: {answer}

점수 (숫자만):""")
    messages = prompt.format_messages(question=question, context=context, answer=answer)
    result = _llm.invoke(messages)
    try:
        return float(result.content.strip())
    except ValueError:
        return 0.5


def _rewrite(original: str, current: str, retry: int) -> str:
    """쿼리 재작성."""
    prompt = ChatPromptTemplate.from_template("""
검색 결과가 부족해 답변 품질이 낮았다. 더 나은 검색을 위해 질문을 재작성하라.

원본 질문: {original}
현재 질문: {current}
시도 횟수: {retry}

재작성된 질문 (한 문장으로):""")
    messages = prompt.format_messages(original=original, current=current, retry=retry)
    result = _llm.invoke(messages)
    return result.content.strip()


def retrieve(state: GraphState) -> GraphState:
    """ChromaDB에서 관련 청크 검색. state.arxiv_id가 있으면 해당 논문 청크만."""
    aid = (state.get("arxiv_id") or "").strip()
    token = aid if aid else None
    docs = _search(state["question"], arxiv_id_token=token)
    return {**state, "documents": docs}


def no_context(state: GraphState) -> GraphState:
    """검색 결과 없음: 고정 안내 답변, 점수 0."""
    return {
        **state,
        "answer": NO_CONTEXT_ANSWER,
        "score": 0.0,
    }


def generate(state: GraphState) -> GraphState:
    """검색된 문서 기반 답변 생성."""
    context = "\n\n".join(state["documents"])
    prompt = ChatPromptTemplate.from_template("""
다음 논문 내용을 바탕으로 질문에 답하라. 논문에 없는 내용은 추측하지 마라.

컨텍스트:
{context}

질문: {question}

답변:""")
    messages = prompt.format_messages(context=context, question=state["question"])
    result = _llm.invoke(messages)
    return {**state, "answer": result.content}


def evaluate(state: GraphState) -> GraphState:
    """답변 품질 평가."""
    score = _score_answer(state["question"], state["answer"] or "", state["documents"])
    return {**state, "score": score}


def rewrite_query(state: GraphState) -> GraphState:
    """쿼리 재작성 + retry_count 증가."""
    new_query = _rewrite(
        state["original_question"],
        state["question"],
        state["retry_count"],
    )
    return {
        **state,
        "question": new_query,
        "retry_count": state["retry_count"] + 1,
    }
