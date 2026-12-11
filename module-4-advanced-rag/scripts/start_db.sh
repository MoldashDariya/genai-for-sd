#!/usr/bin/env bash
# Run ChromaDB as a local server (no Docker needed). Data is persisted in ./chroma_data
cd "$(dirname "$0")/.." || exit 1
export ANONYMIZED_TELEMETRY=False
exec chroma run --host localhost --port "${CHROMA_PORT:-8000}" --path ./chroma_data
