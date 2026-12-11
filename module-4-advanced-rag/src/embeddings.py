"""Embeddings client: turns any text chunk (or user query) into a searchable vector.

Providers:
  * dial   - EPAM AI DIAL (Azure OpenAI compatible), e.g. text-embedding-3-small-1
  * openai - OpenAI or any OpenAI-compatible endpoint, e.g. text-embedding-3-small
  * local  - free offline model all-MiniLM-L6-v2 (ONNX, 384 dims) bundled with ChromaDB
"""
import hashlib
import json
from typing import Dict, List

from .config import PROJECT_ROOT, settings

_CACHE_PATH = PROJECT_ROOT / ".cache" / "embeddings.json"
_CACHE: Dict[str, List[float]] = {}


def _cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


def _load_cache() -> Dict[str, List[float]]:
    if not _CACHE and _CACHE_PATH.exists():
        _CACHE.update(json.loads(_CACHE_PATH.read_text(encoding="utf-8")))
    return _CACHE


def _save_cache() -> None:
    _CACHE_PATH.parent.mkdir(exist_ok=True)
    _CACHE_PATH.write_text(json.dumps(_CACHE), encoding="utf-8")


class EmbeddingsClient:
    def __init__(self, provider: str = settings.embeddings_provider):
        self.provider = provider
        if provider == "dial":
            from openai import AzureOpenAI

            if not settings.dial_api_key:
                raise RuntimeError("DIAL_API_KEY is not set (see .env.example)")
            self._client = AzureOpenAI(
                azure_endpoint=settings.dial_endpoint,
                api_key=settings.dial_api_key,
                api_version=settings.dial_api_version,
            )
            self.model = settings.embedding_model
        elif provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url or None,
            )
            self.model = settings.embedding_model
        elif provider == "local":
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._local = DefaultEmbeddingFunction()
            self.model = "all-MiniLM-L6-v2"
        else:
            raise ValueError(f"Unknown embeddings provider: {provider}")

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def embed(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """Return one vector per input text (cached on disk: same text + model -> same vector)."""
        cache = _load_cache()
        keys = [_cache_key(self.name, t) for t in texts]
        missing = [t for t, k in zip(texts, keys) if k not in cache]
        if missing:
            for t, v in zip(missing, self._embed_uncached(missing, batch_size)):
                cache[_cache_key(self.name, t)] = v
            _save_cache()
        return [cache[k] for k in keys]

    def _embed_uncached(self, texts: List[str], batch_size: int) -> List[List[float]]:
        vectors: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            if self.provider == "local":
                vectors.extend([list(map(float, v)) for v in self._local(batch)])
                continue
            kwargs = {"model": self.model, "input": batch}
            # text-embedding-3-* models support shortening the vector
            if "embedding-3" in self.model and settings.embedding_dimensions:
                kwargs["dimensions"] = settings.embedding_dimensions
            response = self._client.embeddings.create(**kwargs)
            vectors.extend([item.embedding for item in response.data])
        return vectors

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]
