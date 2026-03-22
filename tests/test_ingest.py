from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from src.ingest import (
    delete_chunks_by_arxiv_id,
    fetch_and_store,
    _download_pdf,
    _parse_pdf,
    _chunk_text_embeddings,
)


def test_fetch_and_store_calls_pipeline():
    """fetch_and_store가 download → parse → chunk → save 순서로 호출되는지 확인."""
    with patch("src.ingest._download_pdf") as mock_dl, \
         patch("src.ingest._parse_pdf") as mock_parse, \
         patch("src.ingest._chunk_text_embeddings") as mock_chunk, \
         patch("src.ingest._save_to_chroma") as mock_save:

        mock_dl.return_value = b"fake pdf bytes"
        mock_parse.return_value = "논문 텍스트"
        fake_docs = [Document(page_content="청크1")]
        fake_embeddings = MagicMock()
        mock_chunk.return_value = (fake_docs, fake_embeddings)

        fetch_and_store("https://arxiv.org/pdf/2005.11401")

        mock_dl.assert_called_once_with("https://arxiv.org/pdf/2005.11401")
        mock_parse.assert_called_once_with(b"fake pdf bytes")
        mock_chunk.assert_called_once_with("논문 텍스트", "https://arxiv.org/pdf/2005.11401")
        mock_save.assert_called_once_with(fake_docs, fake_embeddings)


def test_chunk_text_embeddings_returns_docs():
    """텍스트를 청킹하면 Document 리스트와 임베딩 객체를 반환하는지 확인."""
    with patch("src.providers.get_embeddings") as mock_get_emb, \
         patch("src.ingest.get_embeddings") as mock_ingest_emb:
        mock_ingest_emb.return_value = MagicMock()
        text = "단어 " * 500  # 500단어 반복으로 여러 청크 생성
        docs, embeddings = _chunk_text_embeddings(text, "https://arxiv.org/pdf/test")

    assert len(docs) >= 1
    assert all(isinstance(d, Document) for d in docs)
    assert all(d.metadata["source"] == "https://arxiv.org/pdf/test" for d in docs)


def test_chunk_text_embeddings_sets_arxiv_id_from_url():
    """arXiv PDF URL이면 metadata.arxiv_id에 base ID를 넣는다."""
    with patch("src.ingest.get_embeddings") as mock_ingest_emb:
        mock_ingest_emb.return_value = MagicMock()
        text = "단어 " * 500
        docs, _ = _chunk_text_embeddings(text, "https://arxiv.org/pdf/2005.11401.pdf")

    assert docs[0].metadata["arxiv_id"] == "2005.11401"
    assert "2005.11401" in docs[0].metadata["source"]


def test_delete_chunks_by_arxiv_id_calls_chroma_delete():
    with patch("src.ingest.Chroma") as mock_chroma:
        inst = MagicMock()
        inst._collection.delete.return_value = {"deleted": 2}
        mock_chroma.return_value = inst
        n = delete_chunks_by_arxiv_id("2005.11401")
    assert n == 2
    inst._collection.delete.assert_called_once_with(where={"arxiv_id": "2005.11401"})
