"""Load the dataset, split it into chunks, create embeddings and upload everything to ChromaDB.

Usage:  python -m src.ingest [--reset]
"""
import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List

from .config import settings
from .embeddings import EmbeddingsClient
from .vector_store import VectorStore

SEASONS = ("spring", "summer", "autumn", "winter")


def load_records(path: Path) -> List[Dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                record = json.loads(line)
                for field in ("id", "title", "region", "category", "text"):
                    if not record.get(field):
                        raise ValueError(f"{path.name}:{line_no} missing field '{field}'")
                records.append(record)
    return records


def split_text(text: str, size: int, overlap: int) -> List[str]:
    """Sentence-aware splitter: packs whole sentences into chunks of ~size chars with overlap."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: List[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # start the overlap at a word boundary
            current = tail[tail.find(" ") + 1 :] if " " in tail else tail
        current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current.strip())
    return chunks


def build_chunks(records: Iterable[Dict]) -> List[Dict]:
    chunks = []
    for r in records:
        header = f"{r['title']} | region: {r['region']} | category: {r['category']}"
        parts = split_text(r["text"], settings.chunk_size, settings.chunk_overlap)
        for n, part in enumerate(parts):
            seasons = r.get("best_season", [])
            metadata = {
                "source_id": r["id"],
                "title": r["title"],
                "region": r["region"],
                "city": r.get("city", ""),
                "category": r["category"],
                "best_season": ", ".join(seasons),
                "duration": r.get("duration", ""),
                "budget": r.get("budget", ""),
                "tags": ", ".join(r.get("tags", [])),
                "chunk": n,
                "chunks_total": len(parts),
            }
            # Chroma metadata must be scalar -> one boolean flag per season for filtering
            metadata.update({f"season_{s}": s in seasons for s in SEASONS})
            chunks.append(
                {
                    "id": f"{r['id']}#{n}",
                    # the header is embedded together with the text, so a chunk keeps its context
                    "text": f"{header}\n{part}",
                    "metadata": metadata,
                }
            )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest dataset into the vector DB")
    parser.add_argument("--reset", action="store_true", help="drop the collection before loading")
    args = parser.parse_args()

    records = load_records(settings.dataset_path)
    chunks = build_chunks(records)
    print(f"Loaded {len(records)} records -> {len(chunks)} chunks")

    embedder = EmbeddingsClient()
    store = VectorStore()
    store.ping()

    previous = store.collection_model()
    reset = args.reset or (previous is not None and previous != embedder.name)
    if reset and previous and previous != embedder.name:
        print(f"Embedding model changed ({previous} -> {embedder.name}), recreating collection")

    started = time.time()
    vectors = embedder.embed([c["text"] for c in chunks])
    print(f"Created {len(vectors)} embeddings with {embedder.name} (dim={len(vectors[0])}) "
          f"in {time.time() - started:.1f}s")

    total = store.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        metadatas=[c["metadata"] for c in chunks],
        embedding_model=embedder.name,
        reset=reset,
    )
    print(f"Collection '{settings.collection_name}' now has {total} vectors")


if __name__ == "__main__":
    main()
