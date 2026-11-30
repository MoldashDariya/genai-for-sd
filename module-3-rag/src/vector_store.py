"""Thin wrapper around a ChromaDB server: storage + cosine vector search with metadata filters."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .config import settings  # must be imported before chromadb (sets telemetry env)

import chromadb


@dataclass
class SearchHit:
    id: str
    text: str
    metadata: Dict[str, Any]
    distance: float  # cosine distance: 0 = identical, 2 = opposite

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance


class VectorStore:
    def __init__(self, collection_name: str = settings.collection_name):
        self.client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
        self.collection_name = collection_name

    def ping(self) -> int:
        return self.client.heartbeat()

    def get_collection(self, embedding_model: Optional[str] = None, reset: bool = False):
        if reset:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass
        metadata = {"hnsw:space": "cosine"}
        if embedding_model:
            metadata["embedding_model"] = embedding_model
        # embedding_function=None: vectors are always computed by our own EmbeddingsClient
        return self.client.get_or_create_collection(
            name=self.collection_name, metadata=metadata, embedding_function=None
        )

    def upsert(self, ids, documents, embeddings, metadatas, embedding_model: str, reset: bool = False):
        collection = self.get_collection(embedding_model, reset=reset)
        collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
        return collection.count()

    def collection_model(self) -> Optional[str]:
        return (self.get_collection().metadata or {}).get("embedding_model")

    def count(self) -> int:
        return self.get_collection().count()

    def search(self, query_vector: List[float], top_k: int, where: Optional[Dict] = None) -> List[SearchHit]:
        result = self.get_collection().query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchHit(id=i, text=d, metadata=m, distance=dist)
            for i, d, m, dist in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]
