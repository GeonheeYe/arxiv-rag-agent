%% LangGraph Self-RAG 흐름 (graph.py build_graph와 동일)

```mermaid
flowchart TD
    R[retrieve] --> C{documents 비어있음?}
    C -->|예| N[no_context]
    C -->|아니오| G[generate]
    N --> E((END))
    G --> B[evaluate]
    B -->|score 낮고 retry 남음| W[rewrite]
    B -->|score 충분 또는 retry 한도| E
    W --> R
```
