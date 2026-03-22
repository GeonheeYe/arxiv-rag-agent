import pytest

from src.arxiv_util import normalize_arxiv_id_for_filter


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1706.03762", "1706.03762"),
        ("1706.03762v2", "1706.03762"),
        ("https://arxiv.org/abs/1706.03762", "1706.03762"),
        ("https://arxiv.org/pdf/1706.03762.pdf", "1706.03762"),
        ("  2310.11511  ", "2310.11511"),
    ],
)
def test_normalize_arxiv_id_ok(raw, expected):
    assert normalize_arxiv_id_for_filter(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", None, "not-an-id", "arxiv.org/foo"],
)
def test_normalize_arxiv_id_none(raw):
    assert normalize_arxiv_id_for_filter(raw) is None
