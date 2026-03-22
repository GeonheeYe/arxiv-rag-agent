# src/api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.arxiv_util import normalize_arxiv_id_for_filter
from src.ingest import delete_chunks_by_arxiv_id, fetch_and_store
from src.graph import get_app

app = FastAPI(title="arxiv self-rag agent")

class IngestRequest(BaseModel):
    url: str


class DeleteByArxivRequest(BaseModel):
    arxiv_id: str = Field(description="삭제할 논문의 arXiv base ID (예: 1706.03762)")

class QueryRequest(BaseModel):
    question: str
    arxiv_id: str | None = Field(
        default=None,
        description="있으면 metadata.arxiv_id가 이 값과 같은 청크만 검색",
    )

class QueryResponse(BaseModel):
    answer: str
    score: float
    retry_count: int
    retrieved_chunks: int = Field(description="retrieve 단계에서 가져온 청크 개수")

@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        fetch_and_store(req.url)
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ingest/delete-by-arxiv")
def ingest_delete_by_arxiv(req: DeleteByArxivRequest):
    """metadata.arxiv_id가 일치하는 청크만 삭제 (논문 단위 제거)."""
    try:
        deleted = delete_chunks_by_arxiv_id(req.arxiv_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "ok", "deleted": deleted}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    raw_aid = (req.arxiv_id or "").strip()
    if raw_aid:
        normalized = normalize_arxiv_id_for_filter(req.arxiv_id)
        if not normalized:
            raise HTTPException(
                status_code=400,
                detail="유효하지 않은 arxiv_id 형식입니다.",
            )
        arxiv_for_state = normalized
    else:
        arxiv_for_state = ""

    app_graph = get_app()
    init_state = {
        "question": req.question,
        "original_question": req.question,
        "documents": [],
        "answer": None,
        "score": None,
        "retry_count": 0,
        "arxiv_id": arxiv_for_state,
    }
    result = app_graph.invoke(init_state)
    return QueryResponse(
        answer=result["answer"] or "",
        score=float(result["score"] or 0.0),
        retry_count=result["retry_count"],
        retrieved_chunks=len(result["documents"]),
    )

@app.get("/health")
def health():
    return {"status": "ok"}