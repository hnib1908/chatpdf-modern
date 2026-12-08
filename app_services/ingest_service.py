"""PDF ingestion, page-aware chunking, and ChromaDB collection management."""
import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable

TMP_UPLOAD_DIR = Path("tmp") / "uploads"
DB_PATH = "PDF_ChromaDB"


def default_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")


def sanitize_collection_name(filename: str) -> str:
    """Turn a filename into a deterministic, Chroma-safe collection name (<= 63 chars)."""
    base = os.path.splitext(filename)[0]
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", base).strip("_") or "doc"
    short_hash = hashlib.md5(filename.encode("utf-8")).hexdigest()[:6]
    return f"pdf_{slug}_{short_hash}"[:63]


class _SimpleDoc:
    def __init__(self, page_content: str, metadata: dict):
        self.page_content = page_content
        self.metadata = metadata


class _FallbackTextSplitter:
    """Sliding-window character splitter used when langchain_text_splitters is not installed."""

    def __init__(self, chunk_size: int, chunk_overlap: int = 100):
        self.chunk_size = max(1, int(chunk_size))
        self.chunk_overlap = max(0, min(int(chunk_overlap), self.chunk_size - 1))

    def split_text(self, text: str) -> list[str]:
        step = max(1, self.chunk_size - self.chunk_overlap)
        chunks = []
        for start in range(0, len(text), step):
            part = text[start : start + self.chunk_size].strip()
            if part:
                chunks.append(part)
            if start + self.chunk_size >= len(text):
                break
        return chunks


def _make_text_splitter(chunk_size: int, chunk_overlap: int = 100):
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except ImportError:
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter

            return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        except ImportError:
            return _FallbackTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _split_pages_into_documents(
    pages: Iterable[tuple[int, str]],
    filename: str,
    chunk_size: int,
    chunk_overlap: int = 100,
):
    """Split page-tagged markdown segments into Documents carrying source, page, and chunk_index."""
    try:
        from langchain_core.documents import Document
    except ImportError:
        try:
            from langchain.schema import Document
        except ImportError:
            Document = _SimpleDoc

    splitter = _make_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = []
    chunk_idx = 0
    for page_num, page_text in pages:
        cleaned = (page_text or "").strip()
        if not cleaned:
            continue
        for chunk in splitter.split_text(cleaned):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": filename,
                        "page": int(page_num),
                        "chunk_index": chunk_idx,
                    },
                )
            )
            chunk_idx += 1
    return documents


def _extract_pages_simple(pdf_path: str) -> list[tuple[int, str]]:
    import pymupdf4llm

    # Try page_chunks=True first to preserve 1-based page numbers for citations.
    try:
        chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
        if isinstance(chunks, list) and chunks and isinstance(chunks[0], dict):
            pages = []
            for idx, item in enumerate(chunks, start=1):
                meta = item.get("metadata") or {}
                page_no = meta.get("page", idx)
                pages.append((int(page_no), item.get("text", "")))
            return pages
    except TypeError:
        pass

    text = pymupdf4llm.to_markdown(pdf_path)
    return [(1, text)]


def _extract_pages_advanced(pdf_path: str, work_dir: str, filename: str) -> list[tuple[int, str]]:
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from rag_core.md_convertor import Convert2Markdown

    artifact_dict = create_model_dict()
    converter = PdfConverter(artifact_dict=artifact_dict)
    convert2md = Convert2Markdown()
    convert2md.pdf_to_markdown(marker_converter=converter, input_pdf=pdf_path, output_directory=work_dir)
    markdown_path = os.path.join(work_dir, f"{os.path.splitext(filename)[0]}.md")
    return [(1, convert2md._load_file(markdown_path))]


def index_pdf(
    pdf_bytes: bytes,
    filename: str,
    processing_mode: str,
    chunk_size: int,
    db_path: str = DB_PATH,
    embedding_model: str | None = None,
):
    """Extract PDF markdown, split into page-tagged chunks, replace existing collection, and index into Chroma."""
    import chromadb
    from langchain_ollama import OllamaEmbeddings

    try:
        from langchain_chroma import Chroma
    except ImportError:
        from langchain_community.vectorstores import Chroma

    emb_model = embedding_model or default_embedding_model()
    TMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=TMP_UPLOAD_DIR) as work_dir:
        pdf_path = os.path.join(work_dir, os.path.basename(filename))
        with open(pdf_path, "wb") as f:
            f.write(pdf_bytes)

        if processing_mode == "Simple Processing":
            pages = _extract_pages_simple(pdf_path)
        elif processing_mode == "Advanced Processing":
            pages = _extract_pages_advanced(pdf_path, work_dir, os.path.basename(filename))
        else:
            raise ValueError(f"Unknown processing_mode: {processing_mode}")

    documents = _split_pages_into_documents(pages, filename=filename, chunk_size=chunk_size)
    if not documents:
        raise ValueError(f"Không trích xuất được nội dung văn bản từ tệp '{filename}'.")

    collection_name = sanitize_collection_name(filename)

    # Replace existing collection so re-indexing the same file never duplicates chunks.
    client = chromadb.PersistentClient(path=db_path)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    Chroma.from_documents(
        documents=documents,
        embedding=OllamaEmbeddings(model=emb_model),
        collection_name=collection_name,
        collection_metadata={"filename": filename, "embedding_model": emb_model},
        persist_directory=db_path,
    )

    return collection_name, len(documents)


def list_indexed_documents(db_path: str = DB_PATH) -> list[str]:
    """List Chroma collection names corresponding to indexed PDFs."""
    return [col for col, _ in list_indexed_documents_with_labels(db_path)]


def list_indexed_documents_with_labels(db_path: str = DB_PATH) -> list[tuple[str, str]]:
    """Return (collection_name, display_filename) pairs persisted in Chroma collection metadata."""
    import chromadb

    if not os.path.exists(db_path):
        return []
    client = chromadb.PersistentClient(path=db_path)
    out = []
    for col in client.list_collections():
        if not col.name.startswith("pdf_"):
            continue
        meta = col.metadata or {}
        label = meta.get("filename") or col.name
        out.append((col.name, label))
    return out


def delete_document(collection_name: str, db_path: str = DB_PATH) -> None:
    """Delete one PDF collection from ChromaDB."""
    import chromadb

    client = chromadb.PersistentClient(path=db_path)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
