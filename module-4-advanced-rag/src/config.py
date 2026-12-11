"""Central configuration, read from environment variables / .env file."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # silence ChromaDB telemetry


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # --- LLM / embeddings provider: "dial" (EPAM AI DIAL) or "openai" (any OpenAI-compatible API)
    llm_provider: str = _env("LLM_PROVIDER", "dial")
    embeddings_provider: str = _env("EMBEDDINGS_PROVIDER", "dial")  # dial | openai | local

    dial_endpoint: str = _env("DIAL_ENDPOINT", "https://ai-proxy.lab.epam.com")
    dial_api_key: str = _env("DIAL_API_KEY")
    dial_api_version: str = _env("DIAL_API_VERSION", "2025-03-01-preview")

    openai_api_key: str = _env("OPENAI_API_KEY")
    openai_base_url: str = _env("OPENAI_BASE_URL")  # empty -> api.openai.com

    chat_model: str = _env("CHAT_MODEL", "gemini-2.0-flash-lite")
    embedding_model: str = _env("EMBEDDING_MODEL", "text-embedding-3-small-1")
    embedding_dimensions: int = int(_env("EMBEDDING_DIMENSIONS", "1536"))

    # --- Vector database (ChromaDB server)
    chroma_host: str = _env("CHROMA_HOST", "localhost")
    chroma_port: int = int(_env("CHROMA_PORT", "8000"))
    collection_name: str = _env("COLLECTION_NAME", "kazakhstan_travel")

    # --- Retrieval
    chunk_size: int = int(_env("CHUNK_SIZE", "700"))  # characters
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "120"))
    retrieval_strategy: str = _env("RETRIEVAL_STRATEGY", "llm_rerank")  # baseline | llm_rerank
    top_k: int = int(_env("TOP_K", "4"))
    max_distance: float = float(_env("MAX_DISTANCE", "0.75"))  # cosine distance cut-off

    dataset_path: Path = PROJECT_ROOT / "data" / "kazakhstan_travel.jsonl"


settings = Settings()
