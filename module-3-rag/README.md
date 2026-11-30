# Module 3: Steppe Guide — a RAG travel assistant for Kazakhstan

## 🎥 Demo video

### ▶️ [**WATCH THE DEMO VIDEO (Google Drive, ~2.5 min)**](https://drive.google.com/file/d/1a7qNteugtNP2qFXAlBFM_O81nw5UwynR/view?usp=sharing)

> **Video link:** https://drive.google.com/file/d/1a7qNteugtNP2qFXAlBFM_O81nw5UwynR/view?usp=sharing
>
> The video shows every component — project description, dataset, vector database (ChromaDB),
> embeddings client and data ingestion, LLM client, RAG pipeline — and a full demo in the web UI.

---

## 1. Main idea

General-purpose LLMs know Kazakhstan only superficially: they mix up distances, seasons, permits and
local rules, and they make up details. **Steppe Guide** is a chat assistant for travellers that answers
questions about Kazakhstan **only from a curated, annotated knowledge base**. It uses
Retrieval-Augmented Generation (RAG): for every question the most relevant documents are found by
vector search and passed to the LLM together with the question, so the answer is grounded and cites
its sources.

Example questions:
- *"Plan a 2-day trip from Almaty to see canyons and mountain lakes"*
- *"Что попробовать из национальной кухни и где купить еду на сувениры?"*
- *"Can I swim in Big Almaty Lake?"* (the answer is in the dataset: no — it is a drinking-water reservoir)
- *"What should I see in Astana in winter?"*

## 2. Concepts

| Concept | How it is used here |
|---|---|
| **Embeddings** | Every text chunk and every user question is converted into a vector (`gemini-embedding-001`, 3072 dims). Similar meaning → close vectors, regardless of wording or language. |
| **Vector database** | ChromaDB stores chunks, vectors and metadata and performs approximate nearest-neighbour search (HNSW index, cosine distance). |
| **Chunking** | Records are split into sentence-aware chunks (~700 chars, 120 chars overlap). Each chunk is prefixed with `title | region | category` so it keeps context. |
| **Metadata filtering** | Region, category and season are stored as metadata and can be used as hard filters together with vector search (`where` clause). |
| **Relevance threshold** | Chunks with cosine distance > `MAX_DISTANCE` are dropped, so unrelated questions get "no information" instead of hallucinations. |
| **Grounded prompting** | System prompt forbids using facts outside the context, requires citations `[1]`, and asks to answer in the user's language. |

## 3. Architecture / design

```
                    ┌──────────────────────── offline: python -m src.ingest ─────────────────────────┐
 data/*.jsonl  ──►  load + validate  ──►  chunking  ──►  EmbeddingsClient  ──►  ChromaDB (vectors + metadata)
                    └────────────────────────────────────────────────────────────────────────────────┘

 online:
 User ─► UI (Streamlit / CLI) ─► EmbeddingsClient(question) ─► ChromaDB.query(top-k, filters)
                                                                     │
                       answer + sources ◄── LLMClient (DIAL) ◄── system prompt + history + CONTEXT + QUESTION
```

| File | Responsibility |
|---|---|
| [`src/config.py`](src/config.py) | All settings from `.env` (providers, models, DB, retrieval params) |
| [`src/embeddings.py`](src/embeddings.py) | **Embeddings client** — DIAL / OpenAI / free local model |
| [`src/vector_store.py`](src/vector_store.py) | ChromaDB client: upsert, cosine search, metadata filters |
| [`src/ingest.py`](src/ingest.py) | **Data loading script**: validate → chunk → embed → upload |
| [`src/llm.py`](src/llm.py) | **LLM client** to EPAM AI DIAL (or any OpenAI-compatible API) |
| [`src/rag.py`](src/rag.py) | **RAG pipeline**: question → embedding → search → prompt → answer |
| [`app.py`](app.py) | **Web UI** (Streamlit chat with filters, sources and prompt viewer) |
| [`src/cli.py`](src/cli.py) | **CLI UI** (interactive chat, single question, search-only, LLM test) |
| [`data/kazakhstan_travel.jsonl`](data/kazakhstan_travel.jsonl) | **Dataset** |

## 4. Dataset concept

`data/kazakhstan_travel.jsonl` — 31 hand-curated, annotated records (one JSON object per line) covering
the main tourist destinations and practical travel topics. The dataset is small but **representative**:
it covers all main categories, several regions and all seasons.

| Field | Example | Used for |
|---|---|---|
| `id` | `charyn-canyon` | stable chunk ids (`charyn-canyon#0`), idempotent re-upload |
| `title` | `Charyn Canyon` | display, chunk header |
| `region` | `Almaty`, `Akmola`, `Turkistan`, `Mangystau`, `All Kazakhstan` … | filter |
| `city` | `Saty village` | metadata |
| `category` | `city`, `sight`, `nature`, `history`, `food`, `culture`, `practical` | filter |
| `best_season` | `["spring","autumn"]` | filter (`season_spring=True`, …) |
| `duration`, `budget` | `1 day`, `low` | passed to the LLM for planning |
| `tags` | `["canyon","hiking"]` | metadata |
| `text` | description with facts: location, distances, altitude, how to get there, tips | embedded content |

Coverage: Almaty and surroundings (Medeu, Shymbulak, Kok-Tobe, Big Almaty Lake, Charyn, Kolsai,
Kaindy, Altyn-Emel, Tamgaly), Astana (Baiterek, Khan Shatyr, Palace of Peace), the south
(Turkistan, Otrar, Shymkent, Aksu-Zhabagly), the west (Mangystau), Burabay, Baikonur, cuisine,
culture (Nauryz, yurts) and practical info (visa, money & apps, transport, climate).
The texts were compiled with the help of an LLM from publicly known facts and reviewed manually.

## 5. Technical details

| Component | Choice |
|---|---|
| Language | Python 3.9+ |
| Vector DB | **ChromaDB** server, run locally (`chroma run`, or Docker image `chromadb/chroma`), HNSW + cosine |
| Embeddings | Google `gemini-embedding-001` (3072 dims, multilingual) via OpenAI-compatible API; alternatives: DIAL `text-embedding-3-small-1` (1536 dims), or offline `all-MiniLM-L6-v2` (384 dims) |
| LLM | Google `gemini-3.8-flash` via OpenAI-compatible API, temperature 0.2; the EPAM DIAL client (`gemini-2.0-flash-lite` deployment, EPAM VPN required) is also implemented and enabled with `LLM_PROVIDER=dial` |
| UI | Streamlit web chat + CLI |
| Libraries | `chromadb`, `openai`, `streamlit`, `python-dotenv` |

## 6. How to run

```bash
cd module-3-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # put your API key into .env (DIAL or Gemini, see below)
```

1. **Start the vector DB** (in a separate terminal):
   ```bash
   ./scripts/start_db.sh          # or: docker compose up -d
   ```
2. **Load the dataset** (embeddings are created and uploaded):
   ```bash
   python -m src.ingest --reset
   ```
3. **Check the LLM client** (plain request–response):
   ```bash
   python -m src.cli --llm-test
   ```
4. **Check vector search only:**
   ```bash
   python -m src.cli -q "turquoise lake near Almaty" --search-only
   ```
5. **Run the UI:**
   ```bash
   streamlit run app.py           # web UI at http://localhost:8501
   python -m src.cli              # or interactive CLI chat
   ```

**No DIAL key?** Use the free Google Gemini API through its OpenAI-compatible endpoint
(get a key at <https://aistudio.google.com/apikey>) — uncomment the Gemini block in `.env.example`:
`LLM_PROVIDER=openai`, `EMBEDDINGS_PROVIDER=openai`, `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`,
`CHAT_MODEL=gemini-3.8-flash`, `EMBEDDING_MODEL=gemini-embedding-001`. Alternatively set
`EMBEDDINGS_PROVIDER=local` for the offline embedding model. Re-run `python -m src.ingest --reset`
after switching the embedding model.

## 7. Requirements

- Answers must be based on the knowledge base and cite sources; if nothing relevant is found, the assistant says so.
- Supports questions in English, Russian and Kazakh (multilingual embeddings + reply in user's language).
- Optional filters by region, category and season.
- Re-running ingestion is idempotent (upsert by stable ids); changing the embedding model recreates the collection automatically.
- Secrets are kept in `.env` (git-ignored); all settings are configurable without code changes.

## 8. Limitations

- The dataset is small (31 records), so questions about places outside it get "no information".
- Facts such as visa rules, prices and opening hours change; the data is a snapshot and is not updated automatically.
- Multilingual quality depends on the embedding model: the local `all-MiniLM-L6-v2` model works well only for English.
- No re-ranking or hybrid (keyword + vector) search; the relevance threshold is a simple fixed cut-off.
- Conversation history is limited to the last 6 messages; there is no authentication or user storage.
