#!/usr/bin/env bash
# Start the Streamlit web UI (port 8502 by default; ChromaDB must be running: ./scripts/start_db.sh)
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/streamlit run app.py --server.port "${UI_PORT:-8502}"
