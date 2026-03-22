# LangGraph 논문 Self-RAG 에이전트 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** arXiv 논문 URL을 입력받아 PDF를 파싱하고, LangGraph 기반 Self-RAG 패턴으로 질문에 답변하는 에이전트를 구현 후 AWS ECS에 배포한다.

**Architecture:** arXiv URL → PDF 파싱 + ChromaDB 임베딩 → LangGraph 그래프(쿼리 재작성 → 검색 → 답변 생성 → 품질 평가 → 루프) → FastAPI REST API → Docker → AWS ECS/Fargate. 품질 평가가 부족하면 쿼리를 재작성해 최대 3회 재검색한다.

**Tech Stack:** Python 3.11, LangGraph, LangChain, ChromaDB, OpenAI/Claude API, FastAPI, Docker, AWS (ECS, ECR, S3, API Gateway)

---

## 프로젝트 구조

```
arxiv-rag-agent/
├── src/
│   ├── ingest.py        # arXiv PDF 다운로드 + 청킹 + ChromaDB 저장
│   ├── graph.py         # LangGraph 그래프 정의
│   ├── nodes.py         # 각 노드 구현 (rewrite, retrieve, generate, evaluate)
│   ├── state.py         # GraphState 정의
│   └── api.py           # FastAPI 앱
├── tests/
│   ├── test_ingest.py
│   ├── test_nodes.py
│   └── test_graph.py
├── docs/plans/
├── Dockerfile
├── requirements.txt
└── README.md
```

---

### Task 1: 프로젝트 초기 설정

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`

**Step 1: requirements.txt 작성**

```
langgraph>=0.1.0
langchain>=0.1.0
langchain-openai>=0.1.0
langchain-anthropic>=0.1.0
chromadb>=0.4.0
arxiv>=2.1.0
pymupdf>=1.23.0
fastapi>=0.110.0
uvicorn>=0.27.0
python-dotenv>=1.0.0
pytest>=8.0.0
httpx>=0.27.0
boto3>=1.34.0
```

**Step 2: 의존성 설치**

```bash
cd ~/arxiv-rag-agent
pip install -r requirements.txt
```

Expected: 패키지 설치 완료

**Step 3: .env 파일 생성**

```bash
cat > .env << 'EOF'
ANTHROPIC_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here  # 임베딩용
CHROMA_DB_PATH=./chroma_db
EOF
```

**Step 4: __init__.py 생성**

```bash
touch src/__init__.py tests/__init__.py
```

**Step 5: Commit**

```bash
cd ~/arxiv-rag-agent
git init && git add .
git commit -m "chore: init project structure"
```

---

### Task 2: GraphState 정의

**Files:**
- Create: `src/state.py`
- Test: `tests/test_state.py`

**Step 1: 실패 테스트 작성**

```python
# tests/test_state.py
from src.state import GraphState

def test_initial_state():
    state = GraphState(question="논문의 핵심 기여가 무엇인가?")
    assert state["question"] == "논문의 핵심 기여가 무엇인가?"
    assert state["retry_count"] == 0
    assert state["documents"] == []
    assert state["answer"] is None
    assert state["score"] is None
```

**Step 2: 테스트 실행 (실패 확인)**

```bash
pytest tests/test_state.py -v
```
Expected: FAIL — `ModuleNotFoundError`

**Step 3: GraphState 구현**

```python
# src/state.py
from typing import Annotated, Any
from typing_extensions import TypedDict


class GraphState(TypedDict):
    question: str           # 현재 질문 (재작성될 수 있음)
    original_question: str  # 최초 질문 (보존)
    documents: list[str]    # 검색된 청크들
    answer: str | None      # 생성된 답변
    score: float | None     # 품질 평가 점수 (0.0 ~ 1.0)
    retry_count: int        # 재시도 횟수 (max 3)
    arxiv_id: str           # 논문 ID
```

**Step 4: 테스트 실행 (성공 확인)**

```bash
pytest tests/test_state.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/state.py tests/test_state.py
git commit -m "feat: add GraphState definition"
```

---

### Task 3: arXiv PDF 파싱 + ChromaDB 저장 (ingest)

**Files:**
- Create: `src/ingest.py`
- Test: `tests/test_ingest.py`

**Step 1: 실패 테스트 작성**

```python
# tests/test_ingest.py
from unittest.mock import patch, MagicMock
from src.ingest import fetch_and_store

def test_fetch_and_store_returns_arxiv_id():
    with patch("src.ingest._download_pdf") as mock_dl, \
         patch("src.ingest._chunk_and_embed") as mock_embed:
        mock_dl.return_value = b"fake pdf bytes"
        mock_embed.return_value = 10  # 10개 청크 저장됨
        result = fetch_and_store("https://arxiv.org/abs/2005.11401")
    assert result == "2005.11401"

def test_extract_arxiv_id():
    from src.ingest import _extract_id
    assert _extract_id("https://arxiv.org/abs/2005.11401") == "2005.11401"
    assert _extract_id("2005.11401") == "2005.11401"
```

**Step 2: 테스트 실행 (실패 확인)**

```bash
pytest tests/test_ingest.py -v
```
Expected: FAIL

**Step 3: ingest.py 구현**

```python
# src/ingest.py
import re
import urllib.request
from pathlib import Path

import chromadb
import fitz  # pymupdf
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

_CHROMA_PATH = Path("./chroma_db")
_client = chromadb.PersistentClient(path=str(_CHROMA_PATH))
_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


def _extract_id(url_or_id: str) -> str:
    """arXiv URL 또는 ID에서 논문 ID 추출."""
    match = re.search(r"(\d{4}\.\d{4,5})", url_or_id)
    if not match:
        raise ValueError(f"유효한 arXiv ID를 찾을 수 없음: {url_or_id}")
    return match.group(1)


def _download_pdf(arxiv_id: str) -> bytes:
    """arXiv에서 PDF 다운로드."""
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    with urllib.request.urlopen(url) as r:
        return r.read()


def _chunk_and_embed(arxiv_id: str, pdf_bytes: bytes) -> int:
    """PDF 파싱 → 청킹 → ChromaDB 저장. 저장된 청크 수 반환."""
    # PDF 텍스트 추출
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(page.get_text() for page in doc)

    # 청킹
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)

    # ChromaDB에 저장
    collection = _client.get_or_create_collection(arxiv_id)
    embeddings = _embeddings.embed_documents(chunks)
    collection.add(
        ids=[f"{arxiv_id}_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
    )
    return len(chunks)


def fetch_and_store(url_or_id: str) -> str:
    """arXiv URL → PDF 다운로드 → ChromaDB 저장. arxiv_id 반환."""
    arxiv_id = _extract_id(url_or_id)
    pdf_bytes = _download_pdf(arxiv_id)
    n = _chunk_and_embed(arxiv_id, pdf_bytes)
    print(f"[ingest] {arxiv_id}: {n}개 청크 저장 완료")
    return arxiv_id
```

**Step 4: 테스트 실행 (성공 확인)**

```bash
pytest tests/test_ingest.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/ingest.py tests/test_ingest.py
git commit -m "feat: add arXiv PDF ingest with ChromaDB"
```

---

### Task 4: LangGraph 노드 구현

**Files:**
- Create: `src/nodes.py`
- Test: `tests/test_nodes.py`

**Step 1: 실패 테스트 작성**

```python
# tests/test_nodes.py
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
        result = retrieve(_make_state())
    assert len(result["documents"]) == 3

def test_evaluate_high_score_keeps_answer():
    with patch("src.nodes._score_answer") as mock:
        mock.return_value = 0.9
        result = evaluate(_make_state(answer="좋은 답변", documents=["관련 문서"]))
    assert result["score"] == 0.9

def test_rewrite_increments_retry():
    with patch("src.nodes._rewrite") as mock:
        mock.return_value = "재작성된 질문"
        result = rewrite_query(_make_state(retry_count=1))
    assert result["retry_count"] == 2
    assert result["question"] == "재작성된 질문"
```

**Step 2: 테스트 실행 (실패 확인)**

```bash
pytest tests/test_nodes.py -v
```
Expected: FAIL

**Step 3: nodes.py 구현**

```python
# src/nodes.py
import chromadb
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

from src.state import GraphState

load_dotenv()

_llm = ChatAnthropic(model="claude-sonnet-4-6")
_embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
_chroma = chromadb.PersistentClient(path="./chroma_db")


def _search(arxiv_id: str, query: str, k: int = 5) -> list[str]:
    collection = _chroma.get_collection(arxiv_id)
    query_embedding = _embeddings.embed_query(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    return results["documents"][0]


def _score_answer(question: str, answer: str, documents: list[str]) -> float:
    """Claude로 답변 품질 평가. 0.0~1.0 반환."""
    context = "\n".join(documents[:3])
    prompt = ChatPromptTemplate.from_template("""
다음 질문에 대한 답변을 0.0~1.0 사이 숫자로만 평가하라.
0.7 이상이면 충분한 답변이다.

질문: {question}
컨텍스트: {context}
답변: {answer}

점수 (숫자만):""")
    result = _llm.invoke(prompt.format(question=question, context=context, answer=answer))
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
    result = _llm.invoke(prompt.format(original=original, current=current, retry=retry))
    return result.content.strip()


def retrieve(state: GraphState) -> GraphState:
    """ChromaDB에서 관련 청크 검색."""
    docs = _search(state["arxiv_id"], state["question"])
    return {**state, "documents": docs}


def generate(state: GraphState) -> GraphState:
    """검색된 문서 기반 답변 생성."""
    context = "\n\n".join(state["documents"])
    prompt = ChatPromptTemplate.from_template("""
다음 논문 내용을 바탕으로 질문에 답하라. 논문에 없는 내용은 추측하지 마라.

컨텍스트:
{context}

질문: {question}

답변:""")
    result = _llm.invoke(prompt.format(context=context, question=state["question"]))
    return {**state, "answer": result.content}


def evaluate(state: GraphState) -> GraphState:
    """답변 품질 평가."""
    score = _score_answer(state["question"], state["answer"], state["documents"])
    return {**state, "score": score}


def rewrite_query(state: GraphState) -> GraphState:
    """쿼리 재작성 + retry_count 증가."""
    new_query = _rewrite(state["original_question"], state["question"], state["retry_count"])
    return {**state, "question": new_query, "retry_count": state["retry_count"] + 1}
```

**Step 4: 테스트 실행 (성공 확인)**

```bash
pytest tests/test_nodes.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/nodes.py tests/test_nodes.py
git commit -m "feat: add LangGraph nodes (retrieve/generate/evaluate/rewrite)"
```

---

### Task 5: LangGraph 그래프 조립

**Files:**
- Create: `src/graph.py`
- Test: `tests/test_graph.py`

**Step 1: 실패 테스트 작성**

```python
# tests/test_graph.py
from unittest.mock import patch
from src.graph import build_graph, should_retry

def test_should_retry_when_low_score():
    state = {"score": 0.4, "retry_count": 0}
    assert should_retry(state) == "rewrite"

def test_should_end_when_high_score():
    state = {"score": 0.8, "retry_count": 0}
    assert should_retry(state) == "end"

def test_should_end_when_max_retries():
    state = {"score": 0.3, "retry_count": 3}
    assert should_retry(state) == "end"

def test_graph_builds_without_error():
    graph = build_graph()
    assert graph is not None
```

**Step 2: 테스트 실행 (실패 확인)**

```bash
pytest tests/test_graph.py -v
```
Expected: FAIL

**Step 3: graph.py 구현**

```python
# src/graph.py
from langgraph.graph import StateGraph, END

from src.state import GraphState
from src.nodes import retrieve, generate, evaluate, rewrite_query

MAX_RETRIES = 3
SCORE_THRESHOLD = 0.7


def should_retry(state: GraphState) -> str:
    """품질 평가 후 재시도 여부 결정."""
    if state["retry_count"] >= MAX_RETRIES:
        return "end"
    if state["score"] is not None and state["score"] >= SCORE_THRESHOLD:
        return "end"
    return "rewrite"


def build_graph():
    graph = StateGraph(GraphState)

    # 노드 등록
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("evaluate", evaluate)
    graph.add_node("rewrite", rewrite_query)

    # 엣지 연결
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        should_retry,
        {"rewrite": "rewrite", "end": END},
    )
    graph.add_edge("rewrite", "retrieve")

    return graph.compile()


# 싱글턴
_app = None

def get_app():
    global _app
    if _app is None:
        _app = build_graph()
    return _app
```

**Step 4: 테스트 실행 (성공 확인)**

```bash
pytest tests/test_graph.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/graph.py tests/test_graph.py
git commit -m "feat: assemble LangGraph Self-RAG graph"
```

---

### Task 6: FastAPI REST API

**Files:**
- Create: `src/api.py`

**Step 1: api.py 구현**

```python
# src/api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.ingest import fetch_and_store
from src.graph import get_app

app = FastAPI(title="arXiv Self-RAG Agent")


class IngestRequest(BaseModel):
    url: str  # arXiv URL or ID


class QueryRequest(BaseModel):
    arxiv_id: str
    question: str


class QueryResponse(BaseModel):
    answer: str
    score: float
    retry_count: int


@app.post("/ingest")
def ingest(req: IngestRequest):
    """논문 PDF를 ChromaDB에 저장."""
    try:
        arxiv_id = fetch_and_store(req.url)
        return {"arxiv_id": arxiv_id, "status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Self-RAG로 질문에 답변."""
    graph = get_app()
    result = graph.invoke({
        "question": req.question,
        "original_question": req.question,
        "documents": [],
        "answer": None,
        "score": None,
        "retry_count": 0,
        "arxiv_id": req.arxiv_id,
    })
    return QueryResponse(
        answer=result["answer"],
        score=result["score"] or 0.0,
        retry_count=result["retry_count"],
    )


@app.get("/health")
def health():
    return {"status": "ok"}
```

**Step 2: 로컬 실행 테스트**

```bash
cd ~/arxiv-rag-agent
uvicorn src.api:app --reload
# http://localhost:8000/docs 에서 Swagger UI 확인
```

**Step 3: Commit**

```bash
git add src/api.py
git commit -m "feat: add FastAPI REST API"
```

---

### Task 7: Docker 컨테이너화

**Files:**
- Create: `Dockerfile`
- Create: `.dockerignore`

**Step 1: Dockerfile 작성**

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Step 2: .dockerignore 작성**

```
chroma_db/
.env
__pycache__/
*.pyc
tests/
docs/
```

**Step 3: 로컬 빌드 + 실행 테스트**

```bash
docker build -t arxiv-rag-agent .
docker run -p 8000:8000 --env-file .env arxiv-rag-agent
```

Expected: `http://localhost:8000/health` → `{"status": "ok"}`

**Step 4: Commit**

```bash
git add Dockerfile .dockerignore
git commit -m "feat: add Dockerfile"
```

---

### Task 8: AWS ECR + ECS 배포

**사전 조건:** AWS CLI 설치 + `aws configure` 완료

**Step 1: ECR 리포지토리 생성**

```bash
aws ecr create-repository --repository-name arxiv-rag-agent --region ap-northeast-2
# 출력에서 repositoryUri 메모: <account_id>.dkr.ecr.ap-northeast-2.amazonaws.com/arxiv-rag-agent
```

**Step 2: ECR에 이미지 푸시**

```bash
aws ecr get-login-password --region ap-northeast-2 | \
  docker login --username AWS --password-stdin <account_id>.dkr.ecr.ap-northeast-2.amazonaws.com

docker tag arxiv-rag-agent:latest <account_id>.dkr.ecr.ap-northeast-2.amazonaws.com/arxiv-rag-agent:latest
docker push <account_id>.dkr.ecr.ap-northeast-2.amazonaws.com/arxiv-rag-agent:latest
```

**Step 3: ECS Fargate 태스크 정의 생성**

```bash
# task-definition.json 생성 후
aws ecs register-task-definition --cli-input-json file://task-definition.json
```

`task-definition.json` 핵심 내용:
```json
{
  "family": "arxiv-rag-agent",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "512",
  "memory": "1024",
  "containerDefinitions": [{
    "name": "arxiv-rag-agent",
    "image": "<account_id>.dkr.ecr.ap-northeast-2.amazonaws.com/arxiv-rag-agent:latest",
    "portMappings": [{"containerPort": 8000}],
    "environment": [
      {"name": "ANTHROPIC_API_KEY", "value": "your_key"},
      {"name": "OPENAI_API_KEY", "value": "your_key"}
    ]
  }]
}
```

**Step 4: ECS 서비스 생성 및 실행 확인**

```bash
aws ecs create-service \
  --cluster default \
  --service-name arxiv-rag-agent \
  --task-definition arxiv-rag-agent \
  --desired-count 1 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}"
```

**Step 5: Commit**

```bash
git add task-definition.json
git commit -m "feat: add AWS ECS deployment config"
```

---

## 전체 실행 순서 요약

```bash
# 1. 논문 저장
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"url": "https://arxiv.org/abs/2005.11401"}'

# 2. 질문
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"arxiv_id": "2005.11401", "question": "RAG의 핵심 기여가 무엇인가?"}'
```

---

## 면접 어필 포인트

- LangGraph Self-RAG 패턴 (조건 분기 + 루프)
- ChromaDB 벡터 DB 직접 운영
- FastAPI REST API 서빙
- Docker 컨테이너화
- AWS ECR/ECS Fargate 배포 경험
