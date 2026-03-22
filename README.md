# arxiv-rag-agent

arXiv PDF를 받아 **청킹·벡터 저장(Chroma)** 후, **LangGraph 기반 Self-RAG**(`retrieve → generate → evaluate → rewrite`)로 질의에 답하는 실험용 API입니다.

## 기능 요약

- **`POST /ingest`**: arXiv PDF URL 다운로드 → 텍스트 추출 → 청크 → `chroma_db/`에 저장 (`metadata.arxiv_id`에 base ID 저장)
- **`POST /query`**: 질문 + 선택적 `arxiv_id`(해당 논문 청크만 검색)
- **`POST /ingest/delete-by-arxiv`**: `metadata.arxiv_id`가 일치하는 청크 삭제
- 검색 결과가 없으면 **LLM 루프 없이** 고정 안내 문구로 응답 (`no_context` 경로)

## 요구 사항

- Python **3.11+** 권장 (Dockerfile 기준 3.11)
- 로컬 LLM: **vLLM(OpenAI 호환)** + **HuggingFace 임베딩**(기본) 또는 **AWS Bedrock**(`PROVIDER=aws`)

## 설치

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 환경 변수

저장소 루트에 `.env`를 두고 사용합니다. **`.env`는 Git에 올리지 마세요.**

```bash
cp .env.example .env
```

| 변수 | 설명 |
|------|------|
| `PROVIDER` | `local`(기본) 또는 `aws` |
| **local** | `VLLM_BASE_URL`, `VLLM_MODEL`, 선택 `HF_EMBEDDING_MODEL` |
| **aws** | `AWS_REGION`, `AWS_BEDROCK_MODEL`, `AWS_BEDROCK_EMBEDDING_MODEL` 등 (`providers.py` 참고) |

## 실행

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

- 헬스: `GET /health`
- API 문서: 브라우저에서 `http://127.0.0.1:8000/docs`

### curl 예시

`memo.txt`에 더 많은 시나리오가 있습니다.

```bash
curl -sS http://127.0.0.1:8000/health

curl -sS -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://arxiv.org/pdf/2310.11511"}'

curl -sS -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"이 논문을 한 줄로 요약해줘","arxiv_id":"2310.11511"}'
```

## Docker

```bash
docker build -t arxiv-rag-agent .
docker run --rm -p 8000:8000 --env-file .env arxiv-rag-agent
```

컨테이너 안의 `chroma_db`는 이미지/컨테이너가 사라지면 같이 사라집니다. 데이터를 유지하려면 볼륨 마운트를 사용하세요.

## 테스트

```bash
pytest tests/ -q
```

## 디렉터리 구조

```
src/
  api.py          # FastAPI
  graph.py        # LangGraph 조립
  nodes.py        # retrieve / generate / evaluate / rewrite / no_context
  ingest.py       # PDF → Chroma
  providers.py    # LLM·임베딩 팩토리
  arxiv_util.py   # arXiv ID 정규화
  state.py
tests/
docs/             # 설계·플로우 메모
```

## 라이선스

미정 — 필요 시 `LICENSE` 파일을 추가하세요.
