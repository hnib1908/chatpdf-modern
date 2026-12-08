"""Reusable Streamlit UI widgets with HTML escaping and page-aware citation rendering."""
import html
import subprocess

try:
    import streamlit as st
except ImportError:  # allows pure UI formatting helpers to be unit-tested offline
    st = None


def get_available_models():
    """Fetch installed Ollama chat models (excluding embedding-only models)."""
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True)
        models = [
            line.split()[0]
            for line in result.stdout.strip().split("\n")
            if line and "NAME" not in line and "embed" not in line.lower()
        ]
        return models, True
    except Exception:
        return [], False


def render_model_status(is_online: bool):
    dot_class = "online" if is_online else "offline"
    label = "Ollama đang chạy" if is_online else "Không kết nối được Ollama"
    st.markdown(
        f'<div class="status-pill"><span class="status-dot {dot_class}"></span>{label}</div>',
        unsafe_allow_html=True,
    )


def render_doc_chip(name: str, active: bool, key_prefix: str):
    active_class = "active" if active else ""
    safe_name = html.escape(name)
    col1, col2, col3 = st.columns([0.7, 0.15, 0.15])
    with col1:
        st.markdown(f'<div class="doc-chip {active_class}">📄 {safe_name}</div>', unsafe_allow_html=True)
    with col2:
        select_clicked = st.button("✅", key=f"{key_prefix}_select", help="Chọn tài liệu này")
    with col3:
        delete_clicked = st.button("🗑️", key=f"{key_prefix}_delete", help="Xoá tài liệu này")
    return select_clicked, delete_clicked


def format_citation_header(index: int, item, fallback_filename: str | None = None) -> str:
    """Format citation label cleanly with filename and 1-based page number when present."""
    if isinstance(item, dict):
        src = item.get("source") or fallback_filename
        page = item.get("page")
    elif hasattr(item, "source"):
        src = item.source or fallback_filename
        page = getattr(item, "page", None)
    else:
        src = fallback_filename
        page = None

    parts = [f"Đoạn {index}"]
    if src:
        parts.append(str(src))
    if page:
        parts.append(f"Trang {page}")
    if len(parts) == 1:
        return parts[0]
    head = f"{parts[0]} — {parts[1]}"
    if len(parts) > 2:
        head += f" ({parts[2]})"
    return head


def format_citation_html(text: str) -> str:
    """Escape raw PDF chunk HTML so arbitrary tags/scripts inside documents cannot inject markup."""
    return f'<div class="citation-block">{html.escape(text)}</div>'


def render_citation_accordion(sources: list, source_filenames: list[str] | None = None):
    """Collapsible 'Nguồn trích dẫn' accordion shown under an assistant message."""
    if not sources:
        return
    with st.expander(f"📚 Nguồn trích dẫn ({len(sources)} đoạn)"):
        for i, item in enumerate(sources, start=1):
            fallback_name = source_filenames[i - 1] if source_filenames and i - 1 < len(source_filenames) else None
            label = format_citation_header(i, item, fallback_filename=fallback_name)
            if isinstance(item, dict):
                chunk_text = item.get("text", "")
            elif hasattr(item, "text"):
                chunk_text = item.text
            else:
                chunk_text = str(item)
            st.markdown(f"**{label}**")
            st.markdown(format_citation_html(chunk_text), unsafe_allow_html=True)
