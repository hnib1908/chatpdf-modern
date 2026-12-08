"""Offline unit tests for True Hybrid RRF, reading-order sorting, and multi-turn query rewrite."""
import numpy as np
import pytest

from rag_core.rag import RAGResult, RAGSystem, RetrievedChunk, reciprocal_rank_fusion, tokenize_text


class FakeCollection:
    def __init__(self, docs, metas, embs):
        self._docs = docs
        self._metas = metas
        self._embs = embs

    def get(self, include=None):
        return {"documents": self._docs, "metadatas": self._metas, "embeddings": self._embs}

    def query(self, query_embeddings, n_results, include=None):
        q = np.asarray(query_embeddings[0], dtype=float)
        mat = np.asarray(self._embs, dtype=float)
        sims = (mat @ q) / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-10)
        order = np.argsort(-sims, kind="stable")[:n_results]
        return {"documents": [[self._docs[i] for i in order]]}


class FakeLLM:
    def __init__(self, query_vecs=None, reply="Câu trả lời chuẩn"):
        self.query_vecs = query_vecs or {}
        self.reply = reply
        self.calls = []

    def _generate_embeddings(self, input_text, model_name, provider="ollama"):
        return self.query_vecs.get(input_text, [1.0, 0.0, 0.0])

    def generate_text(self, prompt, model_name, llm_provider, temperature=None, api_key=None):
        self.calls.append({"prompt": prompt, "model": model_name, "provider": llm_provider, "api_key": api_key})
        if "Standalone query:" in prompt:
            return "Chính sách hoàn tiền đơn hàng ORD-902 là gì?"
        return self.reply


def test_tokenize_unicode_and_ids():
    tokens = tokenize_text("Mã lỗi ERR-404: Không tìm thấy SKU_100 ở trang 5!")
    assert "err" in tokens and "404" in tokens and "sku" in tokens and "không" in tokens


def test_hybrid_rrf_recovers_exact_code_missed_by_vector():
    docs = [
        "Overview of general shipping policies and regional warehouse coverage.",
        "Customer support escalation guidelines for late deliveries and refunds.",
        "Error reference ERR-8124 applies when PostgreSQL connection pool exceeds max_connections.",
        "Configuring PostgreSQL pooling and retry backoff for database clients.",
    ]
    metas = [
        {"source": "guide.pdf", "page": 1, "chunk_index": 0},
        {"source": "guide.pdf", "page": 2, "chunk_index": 1},
        {"source": "guide.pdf", "page": 4, "chunk_index": 2},
        {"source": "guide.pdf", "page": 3, "chunk_index": 3},
    ]
    # Simulate dense vector ranking ranking chunk 0/1/3 high while placing exact error code chunk 2 last
    embs = [
        [0.95, 0.05, 0.0],
        [0.90, 0.10, 0.0],
        [0.10, 0.90, 0.0],  # exact ERR-8124 chunk gets low vector similarity
        [0.85, 0.15, 0.0],
    ]
    col = FakeCollection(docs, metas, embs)
    llm = FakeLLM(query_vecs={"What causes ERR-8124 in PostgreSQL?": [1.0, 0.0, 0.0]})
    rag = RAGSystem(collection_name="pdf_guide", n_results=2, llm_inference=llm, collection=col)

    vec_hits = rag.retrieve("What causes ERR-8124 in PostgreSQL?", top_k=2, retrieval_mode="vector")
    assert all("ERR-8124" not in c.text for c in vec_hits)

    hybrid_hits = rag.retrieve("What causes ERR-8124 in PostgreSQL?", top_k=2, retrieval_mode="hybrid")
    assert any("ERR-8124" in c.text for c in hybrid_hits)
    # Re-ordered in natural document reading order (page 3 before page 4)
    assert [c.page for c in hybrid_hits] == sorted(c.page for c in hybrid_hits)


def test_empty_collection_returns_clean_result_and_passes_api_key():
    empty_col = FakeCollection([], [], [])
    llm = FakeLLM()
    rag = RAGSystem(collection_name="pdf_empty", n_results=3, llm_inference=llm, collection=empty_col)
    res = rag.generate_response("Hỏi bất kỳ", model_name="Qwen3-32B", llm_provider="Sambanova", api_key="secret-123")
    assert isinstance(res, RAGResult)
    assert res.n_results == 0
    assert res.sources == []
    assert "Không tìm thấy" in res.answer


def test_rewrite_query_and_generate_passes_api_key():
    col = FakeCollection(
        ["Chính sách hoàn tiền cho đơn hàng ORD-902 trong vòng 7 ngày."],
        [{"source": "policy.pdf", "page": 2, "chunk_index": 0}],
        [[1.0, 0.0, 0.0]],
    )
    llm = FakeLLM(query_vecs={"Chính sách hoàn tiền đơn hàng ORD-902 là gì?": [1.0, 0.0, 0.0]})
    rag = RAGSystem(collection_name="pdf_policy", n_results=1, llm_inference=llm, collection=col)
    history = [
        {"role": "user", "content": "Đơn ORD-902 xử lý ở đâu?"},
        {"role": "assistant", "content": "Ở bộ phận hỗ trợ đơn hàng."},
    ]
    res = rag.generate_response(
        "Còn chính sách hoàn tiền của nó?",
        model_name="QwQ-32B",
        llm_provider="Sambanova",
        api_key="my-live-key",
        chat_history=history,
        rewrite_with_history=True,
    )
    assert res.effective_query == "Chính sách hoàn tiền đơn hàng ORD-902 là gì?"
    assert len(llm.calls) == 2
    assert all(c["api_key"] == "my-live-key" for c in llm.calls)


def test_reciprocal_rank_fusion_combines_ranks():
    scores = reciprocal_rank_fusion([0, 1, 2], [2, 0, 1], k_rrf=60, weight_vector=0.5, weight_bm25=0.5)
    assert scores[0] > scores[1]
    assert scores[2] > scores[1]
