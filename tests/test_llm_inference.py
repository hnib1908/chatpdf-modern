"""Offline tests for LLMInference SQLite cache, explicit api_key forwarding, timeout, and error handling."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest

import rag_core.llm_inference as llm_mod
from rag_core.llm_inference import LLMInference, LLMInferenceError, SQLiteEmbeddingCache


def test_sqlite_embedding_cache_hit_and_isolation(tmp_path):
    cache_db = tmp_path / "cache" / "embeddings.db"
    cache = SQLiteEmbeddingCache(cache_db)
    assert cache.get("ollama", "nomic-embed-text", "hello") is None

    cache.set("ollama", "nomic-embed-text", "hello", [0.1, 0.2, 0.3])
    assert cache.get("ollama", "nomic-embed-text", "hello") == [0.1, 0.2, 0.3]
    assert cache.get("ollama", "other-model", "hello") is None


def test_sambanova_explicit_api_key_and_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("API_KEY", "env-key-old")
    llm = LLMInference(cache_path=tmp_path / "cache.db", timeout=15.0)

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "Trả lời từ SambaNova"}}],
        "usage": {"total_tokens": 42},
    }

    fake_requests = SimpleNamespace(post=MagicMock(return_value=mock_resp))
    with patch.object(llm_mod, "requests", fake_requests):
        text, tokens = llm.generate_text(
            prompt="Xin chào",
            model_name="QwQ-32B",
            llm_provider="Sambanova",
            temperature=0.3,
            api_key="sidebar-key-new",
        )

    assert text == "Trả lời từ SambaNova"
    assert tokens == 42
    _, kwargs = fake_requests.post.call_args
    assert kwargs["headers"]["Authorization"] == "Bearer sidebar-key-new"
    assert kwargs["timeout"] == 15.0
    assert kwargs["json"]["temperature"] == 0.3


def test_sambanova_http_failure_raises_clean_error(tmp_path):
    llm = LLMInference(cache_path=tmp_path / "cache.db", timeout=5.0)
    fake_requests = SimpleNamespace(post=MagicMock(side_effect=TimeoutError("timed out")))
    with patch.object(llm_mod, "requests", fake_requests):
        with pytest.raises(LLMInferenceError, match="SambaNova HTTP request failed"):
            llm.generate_text_sambanova("Hi", "QwQ-32B", api_key="key-123")
