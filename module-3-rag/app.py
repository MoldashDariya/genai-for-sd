"""Streamlit web UI for the Steppe Guide RAG assistant.  Run:  streamlit run app.py"""
import streamlit as st

from src.config import settings
from src.rag import RagPipeline, build_where

REGIONS = ["Almaty", "Akmola", "Turkistan", "Shymkent", "Mangystau", "Kyzylorda", "All Kazakhstan"]
CATEGORIES = ["city", "sight", "nature", "history", "food", "culture", "practical"]
SEASONS = ["spring", "summer", "autumn", "winter"]
EXAMPLES = [
    "Plan a 2-day trip from Almaty to see canyons and mountain lakes",
    "Что попробовать из национальной кухни и где купить еду на сувениры?",
    "Can I swim in Big Almaty Lake?",
    "What should I see in Astana in winter?",
]

st.set_page_config(page_title="Steppe Guide - Kazakhstan RAG", page_icon="🏔️", layout="wide")


@st.cache_resource
def get_pipeline() -> RagPipeline:
    return RagPipeline()


with st.sidebar:
    st.header("🔎 Retrieval settings")
    region = st.selectbox("Region", ["Any"] + REGIONS)
    category = st.selectbox("Category", ["Any"] + CATEGORIES)
    season = st.selectbox("Season", ["Any"] + SEASONS)
    top_k = st.slider("Documents to retrieve (top-k)", 1, 8, settings.top_k)
    show_prompt = st.checkbox("Show full prompt sent to the LLM")
    st.divider()
    st.caption(f"LLM: `{settings.llm_provider}:{settings.chat_model}`")
    st.caption(f"Embeddings: `{settings.embeddings_provider}:{settings.embedding_model}`")
    st.caption(f"Vector DB: ChromaDB @ {settings.chroma_host}:{settings.chroma_port}")
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("🏔️ Steppe Guide")
st.write("A travel assistant for Kazakhstan that answers from its own knowledge base (RAG).")

try:
    pipeline = get_pipeline()
    st.sidebar.success(f"Vectors in DB: {pipeline.store.count()}")
except Exception as exc:  # DB down or key missing
    st.error(f"Initialization failed: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
    # shareable links: http://localhost:8501/?q=your+question asks the question on open
    if st.query_params.get("q"):
        st.session_state.pending = st.query_params["q"]

examples_box = st.empty()
if not st.session_state.messages:
    with examples_box.container():
        st.write("**Try one of these:**")
        cols = st.columns(len(EXAMPLES))
        for col, example in zip(cols, EXAMPLES):
            if col.button(example, use_container_width=True):
                st.session_state.pending = example
                st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask about places, food, seasons, visas...") or st.session_state.pop("pending", None)

if question:
    examples_box.empty()  # hide example buttons once the chat starts
    with st.chat_message("user"):
        st.markdown(question)
    where = build_where(
        region=None if region == "Any" else region,
        category=None if category == "Any" else category,
        season=None if season == "Any" else season,
    )
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base and asking the LLM..."):
            try:
                result = pipeline.answer(question, history=history, top_k=top_k, where=where)
            except Exception as exc:
                st.error(f"Error: {exc}")
                st.stop()
        st.markdown(result.answer)
        with st.expander(f"📚 Sources ({len(result.hits)})", expanded=bool(st.query_params.get("q"))):
            if not result.hits:
                st.write("No relevant documents found.")
            for n, hit in enumerate(result.hits, 1):
                m = hit.metadata
                st.markdown(
                    f"**[{n}] {m['title']}** - {m['region']} · {m['category']} · "
                    f"similarity `{hit.similarity:.3f}`"
                )
                st.caption(hit.text.split("\n", 1)[-1])
        if show_prompt:
            with st.expander("🧾 Prompt"):
                st.json(result.prompt)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": result.answer},
    ]
