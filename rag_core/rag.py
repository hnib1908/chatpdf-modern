"""True Hybrid RAG core: Full-Corpus BM25 + Vector Retrieval fused with Reciprocal Rank Fusion (RRF)."""
import logging
import math
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterator, Optional

import numpy as np
from dotenv import load_dotenv

from rag_core.llm_inference import LLMInference, LLMInferenceError

load_dotenv()

VALID_RETRIEVAL_MODES = ("hybrid", "vector", "bm25")


def tokenize_text(text: str) -> list[str]:
    """Unicode-safe word tokenizer supporting Vietnamese, English, and alphanumeric IDs."""
    return re.findall(r"[^\W_]+", (text or "").lower(), flags=re.UNICODE)


class _SimpleBM25Okapi:
    """Deterministic BM25Okapi fallback matching rank_bm25 scoring when rank_bm25 is absent."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.corpus_size = len(corpus)
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / self.corpus_size if self.corpus_size else 0.0
        self.doc_freqs: list[Counter] = []
        df: Counter = Counter()
        for doc in corpus:
            freqs = Counter(doc)
            self.doc_freqs.append(freqs)
            for word in freqs:
                df[word] += 1

        idf_sum = 0.0
        self.idf: dict[str, float] = {}
        negative_idfs = []
        for word, freq in df.items():
            idf = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            self.idf[word] = idf
            idf_sum += idf
            if idf < 0:
                negative_idfs.append(word)
        average_idf = idf_sum / len(self.idf) if self.idf else 0.0
        eps = self.epsilon * average_idf
        for word in negative_idfs:
            self.idf[word] = eps

    def get_scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=float)
        if not self.corpus_size or not self.avgdl:
            return scores
        for q in query:
            idf = self.idf.get(q)
            if idf is None:
                continue
            for idx, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(q, 0)
                if tf:
                    denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                    scores[idx] += idf * (tf * (self.k1 + 1) / denom)
        return scores


def _build_bm25(tokenized_corpus: list[list[str]]):
    try:
        from rank_bm25 import BM25Okapi

        return BM25Okapi(tokenized_corpus)
    except ImportError:
        return _SimpleBM25Okapi(tokenized_corpus)


def _count_tokens(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
        return len(enc.encode(text or ""))
    except Exception:
        return max(1, len((text or "").split()))


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str = ""
    page: Optional[int] = None
    chunk_index: int = 0
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RAGResult:
    answer: str
    sources: list[RetrievedChunk]
    response_time: str
    n_results: int
    input_tokens: int
    output_tokens: int
    model_name: str
    retrieval_mode: str
    effective_query: str


def reciprocal_rank_fusion(
    vector_ranks: list[int],
    bm25_ranks: list[int],
    k_rrf: int = 60,
    weight_vector: float = 0.5,
    weight_bm25: float = 0.5,
) -> dict[int, float]:
    """Compute Reciprocal Rank Fusion scores over 0-based document indices."""
    scores: dict[int, float] = {}
    for rank, doc_idx in enumerate(vector_ranks, start=1):
        scores[doc_idx] = scores.get(doc_idx, 0.0) + weight_vector / (k_rrf + rank)
    for rank, doc_idx in enumerate(bm25_ranks, start=1):
        scores[doc_idx] = scores.get(doc_idx, 0.0) + weight_bm25 / (k_rrf + rank)
    return scores


class RAGSystem:
    """Hybrid RAG pipeline supporting full-corpus BM25 + ChromaDB vector search with RRF."""

    def __init__(
        self,
        collection_name: str,
        db_path: str = "PDF_ChromaDB",
        n_results: int = 5,
        llm_inference: Optional[LLMInference] = None,
        collection=None,
    ):
        if not collection_name:
            raise ValueError("'collection_name' parameter is required.")

        self.collection_name = collection_name
        self.db_path = db_path
        self.n_results = int(n_results)
        self.llm_inference = llm_inference or LLMInference()
        self.logger = self._setup_logging()

        if collection is not None:
            self.collection = collection
        else:
            import chromadb

            self.client = chromadb.PersistentClient(path=self.db_path)
            self.collection = self.client.get_or_create_collection(name=self.collection_name)

    @staticmethod
    def _setup_logging() -> logging.Logger:
        logger = logging.getLogger("chatpdf.rag")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            logger.addHandler(handler)
        return logger

    @staticmethod
    def _format_time(elapsed_seconds: float) -> str:
        minutes = int(elapsed_seconds // 60)
        seconds = int(elapsed_seconds % 60)
        return f"{minutes}m {seconds}s" if minutes else f"{seconds}s"

    def _generate_embeddings(self, text: str) -> list[float]:
        model_name = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
        provider = os.getenv("EMBEDDING_PROVIDER", "ollama")
        return self.llm_inference._generate_embeddings(
            input_text=text, model_name=model_name, provider=provider
        )

    def _load_corpus(self) -> tuple[list[str], list[dict], list[list[float]]]:
        """Load all documents, metadatas, and cached embeddings from the active collection."""
        data = self.collection.get(include=["documents", "metadatas", "embeddings"])
        docs = data.get("documents") or []
        metas = data.get("metadatas") or [{} for _ in docs]
        embs = data.get("embeddings")
        if embs is None:
            embs = []
        return docs, metas, embs

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        retrieval_mode: str = "hybrid",
        k_rrf: int = 60,
        weight_vector: float = 0.5,
        weight_bm25: float = 0.5,
    ) -> list[RetrievedChunk]:
        """Retrieve Top-K chunks across the ENTIRE collection using Hybrid RRF, Vector-only, or BM25-only,
        then re-order selected chunks into natural (page, chunk_index) document order."""
        if retrieval_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"Invalid retrieval_mode '{retrieval_mode}'. Choose from {VALID_RETRIEVAL_MODES}.")

        k = self.n_results if top_k is None else int(top_k)
        docs, metas, embs = self._load_corpus()
        if not docs:
            return []

        n_docs = len(docs)
        candidate_k = min(n_docs, max(20, k * 4))

        # 1. Full-corpus BM25 ranking
        bm25_order: list[int] = []
        if retrieval_mode in ("hybrid", "bm25"):
            tokenized_corpus = [tokenize_text(doc) for doc in docs]
            bm25 = _build_bm25(tokenized_corpus)
            bm25_scores = np.asarray(bm25.get_scores(tokenize_text(query)), dtype=float)
            # Only include positive lexical matches first, then fill deterministically if fewer than candidate_k
            sorted_bm25 = [int(i) for i in np.argsort(-bm25_scores, kind="stable")]
            bm25_order = sorted_bm25[:candidate_k]

        # 2. Dense vector similarity ranking
        vector_order: list[int] = []
        vec_scores = np.zeros(n_docs, dtype=float)
        if retrieval_mode in ("hybrid", "vector"):
            query_vec = np.asarray(self._generate_embeddings(query), dtype=float)
            if len(embs) == n_docs:
                mat = np.asarray(embs, dtype=float)
                q_norm = np.linalg.norm(query_vec) + 1e-10
                d_norms = np.linalg.norm(mat, axis=1) + 1e-10
                vec_scores = (mat @ query_vec) / (d_norms * q_norm)
                vector_order = [int(i) for i in np.argsort(-vec_scores, kind="stable")][:candidate_k]
            else:
                res = self.collection.query(
                    query_embeddings=[query_vec.tolist()],
                    n_results=candidate_k,
                    include=["documents"],
                )
                hit_docs = (res.get("documents") or [[]])[0]
                doc_to_idx = {d: idx for idx, d in enumerate(docs)}
                vector_order = [doc_to_idx[d] for d in hit_docs if d in doc_to_idx]

        # 3. Fuse rankings according to selected retrieval mode
        if retrieval_mode == "vector":
            fused_scores = {idx: float(vec_scores[idx]) if idx < len(vec_scores) else 0.0 for idx in vector_order}
            selected_indices = vector_order[:k]
        elif retrieval_mode == "bm25":
            fused_scores = {idx: 1.0 / (k_rrf + rank) for rank, idx in enumerate(bm25_order, start=1)}
            selected_indices = bm25_order[:k]
        else:
            fused_scores = reciprocal_rank_fusion(
                vector_order,
                bm25_order,
                k_rrf=k_rrf,
                weight_vector=weight_vector,
                weight_bm25=weight_bm25,
            )
            selected_indices = sorted(fused_scores.keys(), key=lambda i: (-fused_scores[i], i))[:k]

        # 4. Re-order final top_k into natural document reading order (page, chunk_index)
        def _sort_key(doc_idx: int) -> tuple[int, int]:
            meta = metas[doc_idx] if doc_idx < len(metas) and metas[doc_idx] else {}
            page_val = meta.get("page")
            chunk_val = meta.get("chunk_index", doc_idx)
            return (int(page_val) if page_val is not None else 0, int(chunk_val))

        ordered_indices = sorted(selected_indices, key=_sort_key)

        chunks_out: list[RetrievedChunk] = []
        for idx in ordered_indices:
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            page_raw = meta.get("page")
            chunks_out.append(
                RetrievedChunk(
                    text=docs[idx],
                    source=str(meta.get("source", "")),
                    page=int(page_raw) if page_raw is not None else None,
                    chunk_index=int(meta.get("chunk_index", idx)),
                    score=round(float(fused_scores.get(idx, 0.0)), 6),
                )
            )
        return chunks_out

    def rewrite_query(
        self,
        query: str,
        chat_history: Optional[list[dict]],
        llm_provider: str,
        model_name: str,
        api_key: Optional[str] = None,
    ) -> str:
        """Condense a multi-turn follow-up question into a standalone search query (safe fallback on failure)."""
        if not chat_history:
            return query
        recent = [m for m in chat_history[-6:] if m.get("role") in ("user", "assistant") and m.get("content")]
        if not recent:
            return query

        history_lines = []
        for m in recent:
            role_lbl = "User" if m["role"] == "user" else "Assistant"
            history_lines.append(f"{role_lbl}: {str(m['content'])[:300]}")
        rewrite_prompt = (
            "Rewrite the follow-up question into a single standalone search query for document retrieval. "
            "Keep original language, technical terms, and IDs. Output ONLY the rewritten query with no quotes or explanation.\n\n"
            "Conversation:\n" + "\n".join(history_lines) + f"\n\nFollow-up question: {query}\nStandalone query:"
        )
        try:
            res = self.llm_inference.generate_text(
                prompt=rewrite_prompt,
                model_name=model_name,
                llm_provider=llm_provider,
                temperature=0.0,
                api_key=api_key,
            )
            rewritten = res[0] if isinstance(res, tuple) else str(res)
            rewritten = rewritten.strip().splitlines()[0].strip() if rewritten and rewritten.strip() else ""
            return rewritten or query
        except Exception:
            return query

    def _get_prompt(self, query: str, sources: list[RetrievedChunk]) -> str:
        formatted_blocks = []
        for item in sources:
            header = f"[{item.source or 'PDF'}" + (f", Trang {item.page}" if item.page else "") + "]"
            formatted_blocks.append(f"{header}\n{item.text}")
        context = "\n\n########\n\n".join(formatted_blocks)
        return f"""
You are an AI assistant specialized in answering questions based **only** on the provided document excerpts.
The excerpts are sorted in document reading order and separated by `########`.

### **Context:**
'''
{context}
'''

### **Question:**
"{query}"

### **Instructions:**
- Answer strictly using facts present in the Context above; if the answer is missing, explicitly state that the document does not contain that information.
- Synthesize clear, concise prose in your own words (use bullet points only when appropriate) and merge overlapping excerpts.
- IMPORTANT: Always answer in the SAME language as the question (e.g., Vietnamese question -> full Vietnamese answer even if the PDF is in English).
### **Answer:**
""".strip()

    def generate_response(
        self,
        query: str,
        model_name: str,
        llm_provider: str = "Ollama",
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        chat_history: Optional[list[dict]] = None,
        rewrite_with_history: bool = False,
    ) -> RAGResult:
        """Retrieve relevant chunks via Hybrid/Vector/BM25 search and generate a grounded completion."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if not model_name:
            raise ValueError("Please select an LLM model.")

        effective_query = (
            self.rewrite_query(query.strip(), chat_history, llm_provider, model_name, api_key=api_key)
            if rewrite_with_history
            else query.strip()
        )
        sources = self.retrieve(effective_query, top_k=self.n_results, retrieval_mode=retrieval_mode)
        if not sources:
            return RAGResult(
                answer="Không tìm thấy đoạn nội dung phù hợp trong tài liệu đã lập chỉ mục.",
                sources=[],
                response_time="0s",
                n_results=0,
                input_tokens=0,
                output_tokens=0,
                model_name=model_name,
                retrieval_mode=retrieval_mode,
                effective_query=effective_query,
            )

        prompt = self._get_prompt(query.strip(), sources)
        est_input_tokens = _count_tokens(prompt)
        start = time.time()

        raw = self.llm_inference.generate_text(
            prompt=prompt,
            model_name=model_name,
            llm_provider=llm_provider,
            temperature=temperature,
            api_key=api_key,
        )
        if isinstance(raw, tuple):
            answer_text, total_tokens = raw
            output_tokens = max(0, int(total_tokens) - est_input_tokens) if total_tokens else _count_tokens(answer_text)
        else:
            answer_text = str(raw)
            output_tokens = _count_tokens(answer_text)

        elapsed = time.time() - start
        return RAGResult(
            answer=answer_text,
            sources=sources,
            response_time=self._format_time(elapsed),
            n_results=len(sources),
            input_tokens=est_input_tokens,
            output_tokens=output_tokens,
            model_name=model_name,
            retrieval_mode=retrieval_mode,
            effective_query=effective_query,
        )

    def stream_response(
        self,
        query: str,
        model_name: str,
        llm_provider: str = "Ollama",
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        chat_history: Optional[list[dict]] = None,
        rewrite_with_history: bool = False,
    ) -> tuple[Iterator[str], list[RetrievedChunk], str]:
        """Prepare retrieval context and return (token_iterator, retrieved_chunks, effective_query)."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if not model_name:
            raise ValueError("Please select an LLM model.")

        effective_query = (
            self.rewrite_query(query.strip(), chat_history, llm_provider, model_name, api_key=api_key)
            if rewrite_with_history
            else query.strip()
        )
        sources = self.retrieve(effective_query, top_k=self.n_results, retrieval_mode=retrieval_mode)
        if not sources:
            def _empty_iter():
                yield "Không tìm thấy đoạn nội dung phù hợp trong tài liệu đã lập chỉ mục."

            return _empty_iter(), [], effective_query

        prompt = self._get_prompt(query.strip(), sources)
        if llm_provider == "Ollama":
            token_iter = self.llm_inference.generate_text_ollama_stream(
                prompt=prompt, model_name=model_name, temperature=temperature
            )
        elif llm_provider == "Sambanova":
            token_iter = self.llm_inference.generate_text_sambanova_stream(
                prompt=prompt, model_name=model_name, temperature=temperature, api_key=api_key
            )
        else:
            raise ValueError("Unsupported LLM provider.")
        return token_iter, sources, effective_query

    def delete_collection(self) -> None:
        self.client.delete_collection(self.collection_name)
