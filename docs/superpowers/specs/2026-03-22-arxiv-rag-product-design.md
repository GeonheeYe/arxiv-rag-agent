# arxiv-rag-agent — 제품형 개선 설계 (B안)

- **작성일:** 2026-03-22  
- **목표:** `arxiv_id`를 실제 검색에 반영하고, 빈 검색 시 동작을 명확히 하며, API 계약을 문서·응답과 일치시킨다.  
- **범위:** 로컬 실험 전제. 인증·과금·배포 하드닝은 별도 스펙으로 미룸 (YAGNI).

---

## 1. 목표·범위·API 계약 (승인됨)

### 목표

- `/query`의 `arxiv_id`가 **검색 범위를 제한**한다는 것이 코드와 문서에서 일치한다.
- 검색 결과가 없을 때 **불필요한 LLM 호출 없이** 사용자에게 이해 가능한 결과를 준다.

### API 계약

| 필드 | 필수 | 의미 |
|------|------|------|
| `question` | 예 | 사용자 질문 |
| `arxiv_id` | 아니오 | 있으면 **해당 ID가 메타데이터 `source`(URL)에 포함된 청크만** 유사도 검색 후보. 없으면 전체 컬렉션 검색 (현행과 동일). |

### `arxiv_id` 정규화

- 입력 예: `1706.03762`, `1706.03762v2`, `https://arxiv.org/abs/1706.03762`  
- 내부 **매칭용 토큰**으로 통일: `arxiv` 표준 ID 부분만 추출해 `1706.03762` 형태로 쓰고, 필터는 `source` 문자열에 해당 서브스트링이 포함되는 조건으로 구성한다.  
- 구현 세부(Chroma `where` vs `where_document`)는 **동작 검증 가능한 최소 구문**으로 선택한다.

---

## 2. 빈 검색 시 그래프 동작

### 원칙

- `documents`가 비어 있으면 **generate / evaluate / rewrite 루프에 들어가지 않는다** (토큰·지연·환각 위험 감소).

### 권장 흐름

1. `retrieve` 이후 **조건 분기**: `len(documents) == 0` 이면 `no_context` 노드로 이동.  
2. `no_context` 노드:  
   - `answer`: 고정 한국어 메시지 (예: 인덱스에 없음 안내).  
   - `arxiv_id`가 요청에 있었는데도 비었으면 문구를 구분할지(선택) — **1차 구현은 단일 메시지**로도 가능.  
   - `score`: `0.0`  
   - `retry_count`: 변경 없음  
3. 그래프 **END**로 종료.

### 그래프 다이어그램 (개념)

```mermaid
flowchart LR
  R[retrieve] --> C{documents 비어있음?}
  C -->|예| N[no_context]
  C -->|아니오| G[generate]
  N --> E((END))
  G --> B[evaluate]
  B --> ...
```

(`graph.py`의 기존 evaluate → rewrite 루프는 `generate` 이후만 유지.)

---

## 3. 에러·HTTP·응답·테스트

### HTTP

- **필터/Chroma 예외**: 구현 단계에서 잘못된 `arxiv_id` 형식 vs 내부 오류를 나눌지 결정. 기본은 **500 로그 + 짧은 detail** 유지하되, 명백한 클라이언트 오류만 400.  
- **정상이지만 컨텍스트 없음**: **200** + 고정 `answer` (제품에서 “빈 결과”를 에러로 보지 않음).

### 응답 확장 (선택, YAGNI 완화)

- `QueryResponse`에 **`retrieved_chunks: int`** (또는 `context_empty: bool`) 추가를 검토.  
- 클라이언트가 UI에서 “검색됨 0건”을 구분하기 쉬움. **1차는 생략 가능**, 답변 문구만으로도 동작 가능.

### 테스트

- **단위:** `arxiv_id` 정규화 함수(추출 로직이 별도 함수면).  
- **통합(모킹):** `retrieve`가 필터를 넘기는지, 빈 리스트 시 `no_context` 경로로 가는지.  
- **수동:** ingest 한 URL + 동일 논문 `arxiv_id`로 query → 컨텍스트 있음; 존재하지 않는 ID → 빈 컨텍스트 메시지.

---

## 4. 구현 시 건드릴 파일 (참고)

- `src/nodes.py` — `_search` 시그니처·필터, (필요 시) 정규화 헬퍼  
- `src/graph.py` — `retrieve` 이후 조건 분기, `no_context` 노드  
- `src/state.py` — 변경 최소 (필요 시 플래그 없이 `documents` 길이로 판단)  
- `src/api.py` — `QueryResponse` 필드 확장 시 스키마·설명  
- `docs/graph-flow.md` — mermaid 갱신  
- `tests/test_graph.py`, `tests/test_nodes.py` — 새 분기·필터

---

## 5. 다음 단계

- 본 문서가 **최종 승인**되면 `writing-plans` 스킬로 구현 플랜(작업 순서·PR 단위)을 만든다.  
- **git commit**은 저장소 정책에 따라 사용자가 명시적으로 요청할 때만 수행한다.
