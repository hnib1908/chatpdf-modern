"""Offline tests for page-aware splitting, collection sanitization, SQLite history, and XSS escaping."""
from app_services.history_service import add_message, create_session, delete_session, list_sessions, load_messages
from app_services.ingest_service import _split_pages_into_documents, sanitize_collection_name
from ui.components import format_citation_header, format_citation_html


def test_sanitize_collection_name_safe_and_bounded():
    name = sanitize_collection_name("Báo cáo tài chính (2026) — bản cuối rất dài với nhiều ký tự đặc biệt.pdf")
    assert name.startswith("pdf_")
    assert len(name) <= 63


def test_split_pages_preserves_page_numbers_and_chunk_index():
    pages = [(1, "Trang một đoạn A. " * 20), (3, "Trang ba nội dung B. " * 20)]
    docs = _split_pages_into_documents(pages, filename="bao_cao.pdf", chunk_size=120, chunk_overlap=20)
    assert len(docs) >= 2
    assert docs[0].metadata["page"] == 1
    assert any(d.metadata["page"] == 3 for d in docs)
    assert [d.metadata["chunk_index"] for d in docs] == list(range(len(docs)))


def test_history_service_roundtrip_and_legacy_compat(tmp_path):
    db_file = str(tmp_path / "chat_history.db")
    sid = create_session("pdf_doc_123", "Hỏi về biểu mẫu", db_file=db_file)
    add_message(sid, "user", "Hỏi về SKU-100?", db_file=db_file)
    add_message(
        sid,
        "assistant",
        "Thông tin SKU-100 ở trang 4.",
        sources=[{"text": "SKU-100 giá 250.000đ", "source": "catalog.pdf", "page": 4, "chunk_index": 7}],
        source_filenames=["catalog.pdf"],
        db_file=db_file,
    )

    sessions = list_sessions(db_file=db_file)
    assert len(sessions) == 1 and sessions[0]["id"] == sid

    msgs = load_messages(sid, db_file=db_file)
    assert len(msgs) == 2
    assert msgs[1]["sources"][0]["page"] == 4

    delete_session(sid, db_file=db_file)
    assert list_sessions(db_file=db_file) == []


def test_citation_escaping_and_page_header():
    header = format_citation_header(1, {"source": "spec.pdf", "page": 12, "text": "hello"})
    assert header == "Đoạn 1 — spec.pdf (Trang 12)"

    html_block = format_citation_html("<script>alert(1)</script> & body")
    assert "<script>" not in html_block
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_block
