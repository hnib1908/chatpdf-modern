"""LLM and embedding inference client for local (Ollama) and cloud (SambaNova) providers."""
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

try:
    import requests
except ImportError:  # lazy/optional HTTP dependency for lightweight test environments
    requests = None

from dotenv import load_dotenv

load_dotenv()

SAMBANOVA_API_URL = "https://api.sambanova.ai/v1/chat/completions"
DEFAULT_CACHE_PATH = Path("cache") / "embeddings_cache.db"


class LLMInferenceError(RuntimeError):
    """Raised when an embedding or LLM completion call fails."""


class SQLiteEmbeddingCache:
    """Thread- and Windows-safe persistent cache mapping SHA256(provider|model|text) -> vector."""

    def __init__(self, db_path: Path | str = DEFAULT_CACHE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    vector_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(provider: str, model_name: str, text: str) -> str:
        raw = f"{provider}|{model_name}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, provider: str, model_name: str, text: str) -> Optional[list[float]]:
        key = self.make_key(provider, model_name, text)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT vector_json FROM embeddings WHERE cache_key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        try:
            vec = json.loads(row[0])
            return vec if isinstance(vec, list) else None
        except json.JSONDecodeError:
            return None

    def set(self, provider: str, model_name: str, text: str, vector: list[float]) -> None:
        key = self.make_key(provider, model_name, text)
        payload = json.dumps(vector)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO embeddings (cache_key, vector_json) VALUES (?, ?)",
                (key, payload),
            )
            conn.commit()


class LLMInference:
    """Unified interface for embeddings, synchronous completions, and token streaming."""

    def __init__(
        self,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        timeout: float = 60.0,
        api_url: str = SAMBANOVA_API_URL,
    ):
        self.cache = SQLiteEmbeddingCache(cache_path)
        self.timeout = float(timeout)
        self.api_url = api_url

    @staticmethod
    def _import_ollama():
        import ollama  # lazy import keeps offline unit tests lightweight

        return ollama

    def _generate_embeddings(
        self,
        input_text: str,
        model_name: str,
        provider: str = "ollama",
    ) -> list[float]:
        """Return embedding vector for `input_text`, serving from SQLite cache when present."""
        cached = self.cache.get(provider, model_name, input_text)
        if cached is not None:
            return cached

        if provider != "ollama":
            raise ValueError(f"Unsupported embedding provider: {provider}")

        try:
            ollama = self._import_ollama()
            resp = ollama.embeddings(model=model_name, prompt=input_text)
            embedding = resp.get("embedding", [])
        except Exception as exc:
            raise LLMInferenceError(f"Ollama embedding failed: {exc}") from exc

        if not embedding:
            raise LLMInferenceError(f"Empty embedding returned by Ollama model '{model_name}'")

        self.cache.set(provider, model_name, input_text, embedding)
        return embedding

    def generate_text_ollama(
        self,
        prompt: str,
        model_name: str,
        temperature: Optional[float] = None,
    ) -> str:
        if not prompt or not model_name:
            raise ValueError("Both 'prompt' and 'model_name' are required")
        try:
            ollama = self._import_ollama()
            options = {"temperature": temperature} if temperature is not None else None
            response = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                options=options,
            )
            return response.get("message", {}).get("content", "")
        except Exception as exc:
            raise LLMInferenceError(f"Ollama generation failed: {exc}") from exc

    def generate_text_ollama_stream(
        self,
        prompt: str,
        model_name: str,
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        if not prompt or not model_name:
            raise ValueError("Both 'prompt' and 'model_name' are required")
        try:
            ollama = self._import_ollama()
            options = {"temperature": temperature} if temperature is not None else None
            stream = ollama.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                options=options,
                stream=True,
            )
            for chunk in stream:
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
        except Exception as exc:
            raise LLMInferenceError(f"Ollama stream failed: {exc}") from exc

    def _resolve_api_key(self, api_key: Optional[str]) -> str:
        resolved = (api_key or os.getenv("API_KEY") or "").strip()
        if not resolved:
            raise LLMInferenceError("SambaNova API key is missing. Set API_KEY in .env or enter it in the sidebar.")
        return resolved

    def generate_text_sambanova(
        self,
        prompt: str,
        model_name: str,
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
    ) -> tuple[str, int]:
        if not prompt or not model_name:
            raise ValueError("Both 'prompt' and 'model_name' are required")

        token_key = self._resolve_api_key(api_key)
        payload: dict = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None:
            payload["temperature"] = temperature

        if requests is None:
            raise LLMInferenceError("The 'requests' library is required for SambaNova API calls.")

        try:
            response = requests.post(
                url=self.api_url,
                headers={
                    "Authorization": f"Bearer {token_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            response_data = response.json()
        except Exception as exc:
            raise LLMInferenceError(f"SambaNova HTTP request failed: {exc}") from exc

        if "error" in response_data:
            msg = response_data["error"].get("message", "Unknown API error")
            raise LLMInferenceError(f"SambaNova API error: {msg}")

        choices = response_data.get("choices") or []
        if not choices:
            raise LLMInferenceError("SambaNova API returned no completion choices.")

        content = choices[0].get("message", {}).get("content", "")
        total_tokens = int(response_data.get("usage", {}).get("total_tokens", 0))
        return content, total_tokens

    def generate_text_sambanova_stream(
        self,
        prompt: str,
        model_name: str,
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
    ) -> Iterator[str]:
        """Stream SSE tokens from SambaNova's OpenAI-compatible chat completions endpoint."""
        if not prompt or not model_name:
            raise ValueError("Both 'prompt' and 'model_name' are required")

        token_key = self._resolve_api_key(api_key)
        payload: dict = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        }
        if temperature is not None:
            payload["temperature"] = temperature

        if requests is None:
            raise LLMInferenceError("The 'requests' library is required for SambaNova streaming.")

        try:
            with requests.post(
                url=self.api_url,
                headers={
                    "Authorization": f"Bearer {token_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                stream=True,
                timeout=self.timeout,
            ) as response:
                response.raise_for_status()
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    delta = ((event.get("choices") or [{}])[0].get("delta") or {}).get("content")
                    if delta:
                        yield delta
        except Exception as exc:
            raise LLMInferenceError(f"SambaNova stream request failed: {exc}") from exc

    def generate_text(
        self,
        prompt: str,
        model_name: str,
        llm_provider: str,
        temperature: Optional[float] = None,
        api_key: Optional[str] = None,
    ):
        if llm_provider == "Ollama":
            return self.generate_text_ollama(prompt, model_name, temperature=temperature)
        if llm_provider == "Sambanova":
            return self.generate_text_sambanova(prompt, model_name, temperature=temperature, api_key=api_key)
        raise ValueError("Unsupported LLM provider. Choose either 'Ollama' or 'Sambanova'.")
