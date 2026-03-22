import sys
import urllib.request
import pymupdf
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.arxiv_util import normalize_arxiv_id_for_filter
from src.providers import get_embeddings


def _download_pdf(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        return r.read()


def _parse_pdf(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    text = "\n".join(page.get_text() for page in doc)
    return text


def _chunk_text_embeddings(text: str, url: str) -> tuple[list[Document], object]:
    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, length_function=len)
    arxiv_id = normalize_arxiv_id_for_filter(url)
    # 3번: 논문 구분은 metadata.arxiv_id(정규화 base ID) + source(URL) 병행
    base_meta: dict = {"source": url}
    if arxiv_id:
        base_meta["arxiv_id"] = arxiv_id
    docs = [
        Document(page_content=chunk, metadata={**base_meta})
        for chunk in splitter.split_text(text)
    ]
    return docs, embeddings


def _save_to_chroma(docs: list[Document], embeddings, persist_directory: str = "chroma_db") -> Chroma:
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory=persist_directory)
    return vectorstore


def fetch_and_store(url: str) -> None:
    """arXiv PDF URL을 받아 파싱 후 ChromaDB에 저장."""
    pdf_bytes = _download_pdf(url)
    text = _parse_pdf(pdf_bytes)
    docs, embeddings = _chunk_text_embeddings(text, url)
    _save_to_chroma(docs, embeddings)


def delete_chunks_by_arxiv_id(arxiv_id: str, persist_directory: str = "chroma_db") -> int:
    """metadata.arxiv_id가 일치하는 청크를 모두 삭제. 삭제된 행 개수를 반환."""
    token = normalize_arxiv_id_for_filter(arxiv_id)
    if not token:
        raise ValueError("유효하지 않은 arxiv_id입니다.")
    embeddings = get_embeddings()
    store = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    result = store._collection.delete(where={"arxiv_id": token})
    return int(result.get("deleted", 0))


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "https://arxiv.org/pdf/2310.11511"
    pdf_bytes = _download_pdf(url)
    print(f"다운로드 완료: {len(pdf_bytes):,} bytes")
    text = _parse_pdf(pdf_bytes)
    docs, embeddings = _chunk_text_embeddings(text, url)
    print(f"청크 완료: {len(docs):,}개")
    _save_to_chroma(docs, embeddings)
    print("ChromaDB 저장 완료: chroma_db/")
