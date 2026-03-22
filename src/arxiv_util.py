"""arXiv ID 정규화 — Chroma metadata `arxiv_id` 필터·매칭용."""
import re


def normalize_arxiv_id_for_filter(raw: str | None) -> str | None:
    """입력을 `NNNN.NNNNN` base ID로 통일. PDF/abs URL도 지원. 유효하지 않으면 None."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    # 순수 ID (선택적 버전 접미사는 URL 매칭용으로 base만 사용)
    m = re.fullmatch(r"(\d{4}\.\d{4,5})(v\d+)?", s, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    # URL
    m = re.search(
        r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(v\d+)?(?:\.pdf)?",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1)
    return None
