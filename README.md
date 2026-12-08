# ChatPDF Modern — Hybrid RAG Document Q&A System

Ứng dụng hỏi–đáp tài liệu PDF đa lượt sử dụng kiến trúc **True Hybrid RAG (Full-Corpus BM25 + Vector Search hợp nhất bằng Reciprocal Rank Fusion)**, viết lại câu hỏi theo ngữ cảnh hội thoại (**Query Rewriting**), trích dẫn nguồn theo **tên tệp + số trang**, chạy cục bộ qua **Ollama** hoặc đám mây qua **SambaNova API**.

---

## Kiến trúc & Điểm nhấn kỹ thuật

```mermaid
flowchart LR
    PDF["PDF Upload (Simple PyMuPDF / Advanced Marker OCR)"] --> Split["Page-Aware Chunker (source, page, chunk_index)"]
    Split --> DB["ChromaDB (Isolated Per-Document Collection)"]
    Q["Câu hỏi người dùng"] --> RW["Multi-turn Query Rewriter (3 lượt gần nhất)"]
    RW --> Vec["Vector Search (nomic-embed-text + SQLite Cache)"]
    RW --> BM25["Full-Corpus BM25Okapi (Unicode-safe Tokenizer)"]
    Vec --> RRF["Reciprocal Rank Fusion (k_rrf = 60, w = 0.5 / 0.5)"]
    BM25 --> RRF
    RRF --> Order["Re-order theo (page, chunk_index)"]
    Order --> LLM["Ollama / SambaNova Streaming + Cite"]
```

### Những tính năng cốt lõi
- **True Hybrid Retrieval + RRF (`rag_core/rag.py`):** Chấm điểm `BM25` trên **toàn bộ chunks** của tài liệu song song với tìm kiếm vector trong ChromaDB, sau đó hợp nhất bằng công thức Reciprocal Rank Fusion (`k_rrf = 60`) và sắp xếp lại Top-K theo đúng thứ tự trang & đoạn đọc tự nhiên (`(page, chunk_index)`). Hỗ trợ chuyển đổi trực tiếp giữa `hybrid`, `vector` và `bm25`.
- **Page-Aware Citations & XSS-Safe UI (`app_services/ingest_service.py`, `ui/components.py`):** Trích xuất số trang gốc (1-based) khi phân tách tài liệu, tái lập chỉ mục sạch sẽ khi upload lại cùng tệp (không trùng chunks), đồng thời thoát mã HTML (`html.escape`) trước khi hiển thị đoạn trích dẫn.
- **Multi-turn Query Rewriting & Persistent SQLite History (`app_services/history_service.py`):** Cô đọng câu hỏi nối tiếp thành truy vấn độc lập dựa trên lịch sử hội thoại và lưu bền vững phiên + trích dẫn có cấu trúc trong `chat_history.db`.
- **SQLite Embedding Cache & Streaming (`rag_core/llm_inference.py`):** Cache embedding theo `SHA-256(provider|model|text)` tại `cache/embeddings_cache.db` tách biệt hoàn toàn khỏi thư mục tạm upload (`tmp/uploads/`), hỗ trợ streaming cả **Ollama** lẫn **SambaNova** (có `timeout`, kiểm tra HTTP status và truyền `api_key` trực tiếp từ sidebar).

---

## Kết quả Benchmark Truy xuất (Offline Retrieval Evaluation)

Đo kiểm trên bộ **20 câu hỏi song ngữ Việt–Anh** (`eval/dataset.json`: 10 câu mã lỗi/tham số chính xác + 10 câu diễn đạt ngữ nghĩa tương đồng trên tài liệu 10 trang) bằng `eval/run_eval.py`:

| Chế độ truy xuất | Hit@1 | Hit@3 | Recall@5 | MRR@5 |
|---|---:|---:|---:|---:|
| `vector` (Dense-only) | 65.0% (13/20) | 85.0% | 95.0% | 0.775 |
| `bm25` (Full-corpus lexical) | 85.0% (17/20) | 95.0% | 100.0% | 0.902 |
| **`hybrid` (BM25 + Vector RRF)** | **80.0% (16/20)** | **100.0%** | **100.0%** | **0.900** |

> Chạy lại benchmark với mô hình embedding Ollama thực: `python -m eval.run_eval --ollama`

---

## Cài đặt và Chạy ứng dụng

### 1. Cài đặt Ollama (tùy chọn khi chạy local)
Tải [Ollama](https://ollama.com/) và kéo sẵn hai mô hình mặc định:
```bash
ollama pull nomic-embed-text:latest
ollama pull qwen2.5:latest
```

### 2. Cài đặt thư viện Python
```bash
python -m venv .venv
source .venv/bin/activate  # hoặc .\.venv\Scripts\activate trên Windows
pip install -r requirements.txt
```

### 3. Khởi động ứng dụng Web
```bash
cp .env.example .env       # Điền API_KEY nếu dùng SambaNova Cloud
streamlit run app.py
```
Truy cập trình duyệt tại `http://localhost:8501`.

### 4. Chạy kiểm thử tự động & đánh giá RAG
```bash
pytest -v
python -m eval.run_eval
```

---

## Cấu trúc dự án

```text
chatpdf-modern/
├── app.py                        # Giao diện Streamlit đa lượt, streaming & cấu hình RAG
├── rag_core/
│   ├── rag.py                    # True Hybrid Retrieval (BM25 + Vector RRF) & Query Rewriting
│   ├── llm_inference.py          # Ollama / SambaNova client, SSE streaming & SQLite embedding cache
│   └── md_convertor.py           # Bộ chuyển đổi PDF sang Markdown (Marker OCR)
├── app_services/
│   ├── ingest_service.py         # Trích xuất PDF kèm số trang, chống trùng collection
│   └── history_service.py        # Lưu trữ lịch sử hội thoại & trích dẫn trong SQLite
├── ui/
│   ├── components.py             # Widget hiển thị trạng thái, doc chip, accordion an toàn HTML
│   └── theme.py                  # Giao diện sáng/tối (Dark/Light mode)
├── tests/                        # Bộ kiểm thử đơn vị pytest (offline, không cần Ollama)
├── eval/                         # Dataset 20 câu hỏi chuẩn & script đánh giá Hit@K / MRR@5
├── LICENSE                       # Giấy phép MIT
└── requirements.txt
```

---

## Giấy phép & Ghi chú

Phát hành theo giấy phép **MIT** ([LICENSE](LICENSE)). Ý tưởng ban đầu được mở rộng từ bài toán *Chat with PDF Locally* nhằm bổ sung kiến trúc giao diện tách lớp, lưu trữ phiên SQLite, trích dẫn theo số trang, True Hybrid RRF toàn văn và bộ kiểm thử/đánh giá định lượng tự động.
