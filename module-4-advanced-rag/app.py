"""Streamlit web UI for the Steppe Guide RAG assistant (Module 4: Advanced RAG).  Run:  streamlit run app.py"""
import html
import json
import time

import altair as alt
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, settings
from eval.metrics import paired_bootstrap_gain
from src.rag import RagPipeline, build_where

REGIONS = ["Almaty", "Akmola", "Turkistan", "Shymkent", "Mangystau", "Kyzylorda", "All Kazakhstan"]
CATEGORIES = ["city", "sight", "nature", "history", "food", "culture", "practical"]
SEASONS = ["spring", "summer", "autumn", "winter"]
EXAMPLES = [
    ("Itinerary", "Plan a 2-day trip from Almaty to see canyons and mountain lakes"),
    ("Food · RU", "Что попробовать из национальной кухни и где купить еду на сувениры?"),
    ("Rules", "Can I swim in Big Almaty Lake?"),
    ("Seasons", "What should I see in Astana in winter?"),
]
COMPARE_EXAMPLES = [
    "Can I swim in Big Almaty Lake?",
    "Как приготовить борщ?",
    "What is the best time to visit Lake Issyk-Kul in Kyrgyzstan?",
    "Үлкен Алматы көлінде шомылуға бола ма?",
    "Plan a 2-day trip from Almaty to see canyons and mountain lakes.",
]
MODES = {"llm_rerank": "Advanced — LLM re-ranking (Module 4)", "baseline": "Baseline — vector search (Module 3)"}
SHORT = {"llm_rerank": "Advanced · LLM re-ranking", "baseline": "Baseline · vector search"}
RESULTS = PROJECT_ROOT / "eval" / "results"

INK, MUTED, LINE, SAND, ACCENT, OCHRE = "#141414", "#6F6A62", "#E4DED3", "#F5F1EA", "#B4532A", "#C9A227"
USER_AVATAR, BOT_AVATAR = ":material/person:", ":material/landscape:"

st.set_page_config(page_title="Steppe Guide · Advanced RAG", page_icon=":material/landscape:", layout="wide")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Inter', -apple-system, 'Helvetica Neue', Arial, sans-serif;}}
h1, h2, h3, h4, h5, .display, .wordmark {{font-family: 'Manrope', 'Inter', sans-serif !important;}}
.block-container {{padding-top: 2.2rem; max-width: 1180px;}}
[data-testid="stHeader"] {{background: transparent;}}

/* ---- top bar */
.topbar {{display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid {INK};
          padding: 0 0 12px 0; margin-bottom: 34px;}}
.wordmark {{font-size: 1.35rem; font-weight: 600; letter-spacing: .02em; color: {INK};}}
.topbar .meta {{font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; color: {MUTED};}}

/* ---- hero */
.display {{font-weight: 500; text-transform: uppercase; color: {INK}; line-height: .98; letter-spacing: -.02em;
           font-size: clamp(2.2rem, 5.6vw, 4.4rem); margin: 0;}}
.display .l2 {{display: block; text-align: right;}}
.hero-row {{display: flex; flex-wrap: wrap; gap: 28px; justify-content: space-between; align-items: flex-end;
            margin: 26px 0 26px 0;}}
.hero-row p {{max-width: 440px; color: #3B3833; font-size: 1rem; line-height: 1.5; margin: 0;}}
.facts {{display: grid; grid-template-columns: auto auto; gap: 4px 22px; font-size: .78rem;}}
.facts span:nth-child(odd) {{color: {MUTED}; text-transform: uppercase; letter-spacing: .12em;}}
.facts span:nth-child(even) {{color: {INK}; font-weight: 500;}}
.facts .on {{color: {ACCENT} !important;}}
.landscape {{display: block; width: 100%; height: clamp(150px, 22vw, 260px); margin-bottom: 6px;}}
.figcap {{font-size: .72rem; color: {MUTED}; letter-spacing: .08em; text-transform: uppercase; margin-bottom: 30px;}}

/* ---- section labels */
.label {{font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; color: {INK}; margin: 6px 0 10px 0;}}
.label:before {{content: ""; display: inline-block; width: 7px; height: 7px; background: {INK}; margin-right: 8px;
                vertical-align: 1px;}}
.lede {{color: #3B3833; font-size: .98rem; max-width: 640px; margin-bottom: 14px;}}

/* ---- tabs */
.stTabs [data-baseweb="tab-list"] {{gap: 28px; border-bottom: 1px solid {LINE};}}
.stTabs [data-baseweb="tab"] {{font-size: .8rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
                               padding: 10px 0;}}
.stTabs [data-baseweb="tab-highlight"] {{background: {INK}; height: 2px;}}

/* ---- buttons, inputs: square, editorial */
.stButton button, .stFormSubmitButton button {{border-radius: 0; border: 1px solid {INK}; font-weight: 500;
  letter-spacing: .01em; transition: background .15s, color .15s;}}
.stButton button[kind="primary"] {{background: {INK}; color: #fff; padding: 0 22px;}}
.stButton button[kind="primary"]:hover {{background: {ACCENT}; border-color: {ACCENT};}}
.stButton button[kind="secondary"]:hover {{background: {INK}; color: #fff; border-color: {INK};}}
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"],
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] textarea {{border-radius: 0 !important;}}
[data-testid="stChatInput"] > div {{border: 1px solid {INK} !important; background: #fff !important;}}
[data-testid="stExpander"] details {{border-radius: 0; border: 1px solid {LINE};}}
[data-testid="stExpander"] summary p {{font-size: .86rem; font-weight: 500;}}
div[data-testid="stStatusWidget"], [data-testid="stStatus"] details {{border-radius: 0;}}

/* example prompts: rows with an arrow, like editorial article teasers */
[class*="st-key-ex"] button {{justify-content: flex-start; text-align: left; min-height: 96px; border-color: {LINE};
  background: #fff; padding: 12px 16px;}}
[class*="st-key-ex"] button p {{font-size: .93rem; line-height: 1.35;}}
[class*="st-key-ex"] button:after {{content: "→"; margin-left: auto; padding-left: 14px; font-size: 1.1rem;}}
[class*="st-key-ex"] button:hover {{border-color: {INK};}}

/* ---- chat */
[data-testid="stChatMessage"] {{background: transparent; border-bottom: 1px solid {LINE}; border-radius: 0;
                                padding: 18px 0;}}
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2 {{font-size: 1.2rem; margin-top: .6rem;}}
[data-testid="stChatMessage"] h3, [data-testid="stChatMessage"] h4 {{font-size: 1.04rem; margin-top: .5rem;}}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] {{border-radius: 0; background: {INK}; color: #fff;}}
[data-testid^="stChatMessageAvatar"] * {{color: #fff !important; fill: #fff !important;}}

/* ---- source cards: thin rules, no shadows */
.src {{border-top: 1px solid {LINE}; padding: 12px 0 12px 0;}}
.src .t {{font-family: 'Manrope', sans-serif; font-weight: 600; color: {INK}; font-size: .98rem;}}
.src .m {{color: {MUTED}; font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; margin-top: 3px;}}
.src .x {{color: #3B3833; font-size: .88rem; margin-top: 7px; line-height: 1.5;}}
.src.drop .t {{color: #9A948A; font-weight: 500;}}
.tag {{display: inline-block; font-size: .68rem; letter-spacing: .1em; text-transform: uppercase; margin-left: 10px;
       vertical-align: 2px; color: {MUTED};}}
.tag:before {{content: ""; display: inline-block; width: 7px; height: 7px; margin-right: 5px; background: currentColor;}}
.tag.r3 {{color: {ACCENT};}} .tag.r2 {{color: {OCHRE};}} .tag.r1, .tag.r0 {{color: #B3ADA3;}}
.tag.d {{color: {MUTED};}} .tag.d:before {{display: none;}}
.dropped-h {{font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: {MUTED};
             margin: 16px 0 2px 0;}}
.empty {{border-left: 3px solid {OCHRE}; background: {SAND}; padding: 12px 16px; color: #5A4A1E; font-size: .9rem;}}

/* ---- callouts */
.verdict {{border-left: 3px solid {ACCENT}; background: {SAND}; padding: 14px 18px; margin: 10px 0 22px 0;
           color: {INK}; font-size: .93rem; line-height: 1.5;}}
.verdict.warn {{border-left-color: {OCHRE};}}
.verdict .k {{font-size: .7rem; letter-spacing: .16em; text-transform: uppercase; color: {ACCENT}; display: block;
              margin-bottom: 4px; font-weight: 600;}}
.verdict.warn .k {{color: #8A6A10;}}
.diag {{border: 1px solid {INK}; padding: 22px 26px; margin: 10px 0;}}
.diag h3 {{margin: 0 0 8px 0; text-transform: uppercase; font-weight: 500; letter-spacing: -.01em;}}
.diag code {{font-size: .85rem;}}

/* ---- how it works */
.flow {{display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); border-top: 1px solid {INK};}}
.step {{padding: 14px 16px 6px 0; font-size: .86rem; color: #3B3833; line-height: 1.45;}}
.step .n {{font-family: 'Manrope', sans-serif; font-size: 1.9rem; font-weight: 500; color: {INK}; display: block;
           line-height: 1;}}
.step b {{display: block; color: {INK}; font-size: .8rem; letter-spacing: .1em; text-transform: uppercase;
          margin: 8px 0 4px 0;}}
.step.new .n {{color: {ACCENT};}}

/* ---- metrics */
div[data-testid="stMetric"] {{border: 1px solid {LINE}; border-radius: 0; padding: 14px 16px; background: #fff;}}
[data-testid="stMetricLabel"] p {{font-size: .72rem !important; letter-spacing: .12em; text-transform: uppercase;
                                  color: {MUTED};}}
[data-testid="stMetricValue"] {{font-family: 'Manrope', sans-serif; font-weight: 500;}}
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div,
[data-testid="stMetricDelta"] div {{white-space: normal !important; overflow: visible !important;
                                    text-overflow: clip !important;}}
.col-h {{font-family: 'Manrope', sans-serif; font-size: 1.5rem; font-weight: 500; text-transform: uppercase;
         margin: 0; letter-spacing: -.01em;}}
.col-h.adv {{color: {ACCENT};}}
.col-sub {{font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; margin-bottom: 10px;}}

/* ---- sidebar */
section[data-testid="stSidebar"] {{border-right: 1px solid {LINE};}}
section[data-testid="stSidebar"] .label {{margin-top: 4px;}}
.side-meta {{font-size: .74rem; color: {MUTED}; line-height: 1.7;}}
.side-meta code {{font-size: .72rem; background: transparent; padding: 0; color: {INK};}}

/* ---- footer */
.footer {{border-top: 1px solid {INK}; margin-top: 70px; padding-top: 22px;}}
.footer .cols {{display: flex; flex-wrap: wrap; gap: 18px 60px; font-size: .8rem; color: #3B3833;}}
.footer .cols div span {{display: block; font-size: .68rem; letter-spacing: .14em; text-transform: uppercase;
                         color: {MUTED}; margin-bottom: 4px;}}
.footer .big {{font-family: 'Manrope', sans-serif; font-weight: 500; text-transform: uppercase; color: {INK};
               font-size: clamp(3rem, 11.5vw, 9.4rem); line-height: .9; letter-spacing: -.03em;
               text-align: right; margin: 30px 0 8px 0; white-space: nowrap;}}
.footer .fine {{font-size: .72rem; color: {MUTED}; padding-bottom: 20px;}}
</style>
""",
    unsafe_allow_html=True,
)

LANDSCAPE_SVG = f"""<svg class="landscape" viewBox="0 0 1200 260" preserveAspectRatio="xMidYMid slice"
 xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Illustration: Tian Shan peaks above Charyn Canyon and the steppe">
<rect width="1200" height="260" fill="#EEE7DB"/>
<circle cx="930" cy="70" r="34" fill="#E4C9A8"/>
<path d="M0 150 L90 98 L150 128 L250 54 L330 116 L410 80 L500 132 L590 62 L660 104 L760 46 L860 120 L950 84 L1040 126
 L1120 70 L1200 110 L1200 260 L0 260Z" fill="#A9B0AE"/>
<path d="M250 54 L272 70 L262 72 L250 66 L238 74 L230 68Z M590 62 L612 78 L600 80 L590 74 L578 82 L571 76Z
 M760 46 L786 64 L772 66 L760 58 L748 68 L739 62Z M1120 70 L1140 84 L1130 86 L1120 80 L1110 87 L1103 82Z" fill="#FFFFFF"/>
<path d="M0 176 L140 140 L300 160 L470 132 L640 156 L820 128 L1000 150 L1200 134 L1200 260 L0 260Z" fill="#7E8A8A"/>
<path d="M0 214 L0 182 L70 182 L82 170 L180 170 L194 186 L300 186 L312 166 L430 166 L446 188 L540 188 L548 176 L640 176
 L652 196 L760 196 L772 172 L900 172 L914 190 L1010 190 L1022 168 L1130 168 L1140 184 L1200 184 L1200 214Z" fill="{ACCENT}"/>
<path d="M0 222 L0 204 L120 204 L132 194 L250 194 L262 208 L380 208 L392 198 L520 198 L534 212 L700 212 L712 200
 L860 200 L874 214 L1000 214 L1012 202 L1200 202 L1200 222Z" fill="#8E3F22"/>
<path d="M0 260 L0 226 C200 214 400 232 600 222 C800 212 1000 230 1200 220 L1200 260Z" fill="#D7BE88"/>
<path d="M0 260 L0 242 C260 234 520 250 760 240 C940 233 1080 246 1200 238 L1200 260Z" fill="#C2A36A"/>
<g fill="#F5F1EA" stroke="#141414" stroke-width="1.2">
 <path d="M300 236 L300 226 Q312 214 324 226 L324 236Z"/>
</g>
<path d="M300 226 Q312 214 324 226" fill="none" stroke="#141414" stroke-width="1.2"/>
<line x1="312" y1="216" x2="312" y2="212" stroke="#141414" stroke-width="1.2"/>
</svg>"""


@st.cache_resource
def get_pipeline(strategy: str) -> RagPipeline:
    return RagPipeline(strategy=strategy)


def label(text: str) -> None:
    st.markdown(f'<div class="label">{html.escape(text)}</div>', unsafe_allow_html=True)


def source_card(hit, n=None, grade=None, dropped=False, text=True) -> str:
    m = hit.metadata
    cls = "src drop" if dropped else "src"
    tag = f'<span class="tag r{grade}">relevance {grade}/3</span>' if grade is not None else ""
    num = f"{n:02d} — " if n else ""
    body = html.escape(hit.text.split("\n", 1)[-1])
    excerpt = f'<div class="x">{body[:420]}{"…" if len(body) > 420 else ""}</div>' if text else ""
    return (f'<div class="{cls}"><span class="t">{num}{html.escape(m["title"])}</span>{tag}'
            f'<span class="tag d">distance {hit.distance:.2f}</span>'
            f'<div class="m">{html.escape(m["region"])} · {m["category"]} · best season: {m["best_season"] or "any"}'
            f'</div>{excerpt}</div>')


def explain_error(exc: Exception) -> str:
    """Turn a raw exception into a short, actionable message for the user."""
    msg = str(exc)
    low = msg.lower()
    if "429" in msg or "quota" in low or "rate" in low or "resource_exhausted" in low:
        return "The LLM provider is rate-limiting requests. Wait ~30 seconds and ask again."
    if "401" in msg or "403" in msg or "api key" in low or "api_key" in low or "permission" in low:
        return ("The API key was rejected. Check the API key (`OPENAI_API_KEY` / `DIAL_API_KEY`) in `.env` "
                "and restart the app.")
    if "connect" in low or "timed out" in low or "timeout" in low or "name resolution" in low:
        return "Could not reach a service (ChromaDB or the LLM API). Check that ChromaDB is running and you are online."
    return f"Something went wrong: {msg[:300]}"


def render_dropped(candidates, hits, grades, heading="Filtered out by the re-ranker"):
    kept = {h.metadata["source_id"] for h in hits}
    dropped = [c for c in candidates if c.metadata["source_id"] not in kept]
    if dropped:
        st.markdown(f'<div class="dropped-h">{heading} · {len(dropped)}</div>', unsafe_allow_html=True)
        for c in dropped:
            st.markdown(source_card(c, grade=grades.get(c.metadata["source_id"], 0), dropped=True, text=False),
                        unsafe_allow_html=True)


def render_sources(hits, grades, candidates, expanded=False, key=""):
    with st.expander(f"Sources used · {len(hits)}", expanded=expanded, icon=":material/menu_book:"):
        if not hits:
            st.markdown('<div class="empty">No relevant documents in the knowledge base — '
                        'the assistant answers honestly instead of guessing.</div>', unsafe_allow_html=True)
        for n, h in enumerate(hits, 1):
            st.markdown(source_card(h, n, grades.get(h.metadata["source_id"])), unsafe_allow_html=True)
        render_dropped(candidates, hits, grades, "Filtered out by the re-ranker as irrelevant")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    label("Retrieval")
    mode = st.radio("Mode", list(MODES), format_func=MODES.get,
                    index=list(MODES).index(settings.retrieval_strategy), label_visibility="collapsed")
    top_k = st.slider("Max documents in context (top-k)", 1, 8, settings.top_k)
    with st.expander("Metadata filters", icon=":material/tune:"):
        region = st.selectbox("Region", ["Any"] + REGIONS)
        category = st.selectbox("Category", ["Any"] + CATEGORIES)
        season = st.selectbox("Season", ["Any"] + SEASONS)
    show_prompt = st.checkbox("Show the prompt sent to the LLM")
    st.divider()
    label("System")
    st.markdown(
        f'<div class="side-meta">LLM&nbsp;&nbsp;<code>{html.escape(settings.chat_model)}</code><br>'
        f'Embeddings&nbsp;&nbsp;<code>{html.escape(settings.embedding_model)}</code><br>'
        f'ChromaDB&nbsp;&nbsp;<code>{settings.chroma_host}:{settings.chroma_port}</code></div>',
        unsafe_allow_html=True)
    st.write("")
    if st.button("Clear chat", icon=":material/delete:", use_container_width=True):
        st.session_state.messages = []

where = build_where(None if region == "Any" else region, None if category == "Any" else category,
                    None if season == "Any" else season)

st.markdown('<div class="topbar"><span class="wordmark">STEPPE GUIDE</span>'
            '<span class="meta">Advanced RAG · Module 4</span></div>', unsafe_allow_html=True)

try:
    pipeline = get_pipeline(mode)
    n_vectors = pipeline.store.count()
except Exception as exc:  # DB down or key missing -> tell the user exactly how to fix it
    st.markdown(
        f"""<div class="diag"><h3>The assistant can't start yet</h3>
{html.escape(explain_error(exc))}<br><br>
Most often ChromaDB is not running. Start it in a separate terminal, then press Retry:<br>
<code>./scripts/start_db.sh</code><br>
<span style="color:{MUTED};font-size:.8rem">Expected at {settings.chroma_host}:{settings.chroma_port}</span></div>""",
        unsafe_allow_html=True)
    if st.button("Retry", icon=":material/refresh:", type="primary"):
        st.cache_resource.clear()
        st.rerun()
    st.stop()

if n_vectors == 0:
    st.warning("The knowledge base is empty. Load the documents once with `python -m src.ingest --reset`, "
               "then reload the page.", icon=":material/inventory_2:")
    st.stop()

active_filters = [v for v in (region, category, season) if v != "Any"]

filter_fact = (f'<span>Filter</span><span class="on">{html.escape(" · ".join(active_filters))}</span>'
               if active_filters else "")
st.markdown(
    f"""<h1 class="display">Kazakhstan, answered<span class="l2">from the source</span></h1>
<div class="hero-row">
<p>A travel assistant that answers only from its curated knowledge base and cites every source —
now with two-stage retrieval and LLM re-ranking, so only the documents that matter reach the model.</p>
<div class="facts"><span>Mode</span><span class="{'on' if mode == 'llm_rerank' else ''}">{SHORT[mode]}</span>
<span>Knowledge base</span><span>{n_vectors} chunks · 31 places</span>
<span>Languages</span><span>EN · RU · KZ</span>{filter_fact}</div>
</div>
{LANDSCAPE_SVG}
<div class="figcap">Tian Shan · Charyn Canyon · the steppe</div>""",
    unsafe_allow_html=True,
)

tab_chat, tab_compare, tab_eval = st.tabs(["Chat", "Baseline vs Advanced", "Evaluation"])

# ---------------------------------------------------------------- chat
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []
        if st.query_params.get("q"):  # shareable links: ?q=your+question
            st.session_state.pending = st.query_params["q"]

    chat_area = st.container()  # messages go above the input box
    question = st.chat_input("Ask in English, русский or қазақша…", max_chars=1000)
    question = question or st.session_state.pop("pending", None)
    if question is not None and not question.strip():
        question = None

    with chat_area:
        if not st.session_state.messages and not question:
            label("How the advanced mode works")
            st.markdown(
                """<div class="flow">
<div class="step"><span class="n">01</span><b>Wide search</b>Vector search pulls up to 8 candidate places so nothing relevant is missed.</div>
<div class="step new"><span class="n">02</span><b>LLM re-ranking</b>The LLM grades every candidate 0–3 for <i>this</i> question, in any language.</div>
<div class="step new"><span class="n">03</span><b>Keep only relevant</b>Grades below 2 are dropped; an empty context means an honest “no information”.</div>
<div class="step"><span class="n">04</span><b>Grounded answer</b>The LLM answers from the kept documents and cites them as [1], [2].</div>
</div>""", unsafe_allow_html=True)
            st.caption("Switch to Baseline in the sidebar to see the Module 3 behaviour, or open "
                       "Baseline vs Advanced to compare both on one question.")
            st.write("")
            label("Try one of these")
            for r, row in enumerate((EXAMPLES[:2], EXAMPLES[2:])):
                for c, (col, (kind, example)) in enumerate(zip(st.columns(2), row)):
                    if col.button(f"**{kind}** · {example}", key=f"ex{r * 2 + c}", use_container_width=True):
                        st.session_state.pending = example
                        st.rerun()

    with chat_area:
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"], avatar=USER_AVATAR if msg["role"] == "user" else BOT_AVATAR):
                if msg.get("error"):
                    st.error(msg["content"], icon=":material/error:")
                    continue
                st.markdown(msg["content"])
                if msg.get("result"):
                    r = msg["result"]
                    st.caption(f"{MODES[r.strategy]} · {r.seconds:.1f}s")
                    render_sources(r.hits, r.grades, r.candidates, key=str(i))

        if question:
            question = question.strip()
            history = [{"role": m["role"], "content": m["content"]}
                       for m in st.session_state.messages if not (m.get("error") or m.get("failed"))]
            with st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(question)
            with st.chat_message("assistant", avatar=BOT_AVATAR):
                started = time.time()
                result, error = None, None
                with st.status("Searching the knowledge base…", expanded=False) as status:
                    try:
                        st.write("Vector search" + (" — wide pool of candidates" if mode == "llm_rerank" else ""))
                        hits = pipeline.retrieve(question, top_k=top_k, where=where)
                        if mode == "llm_rerank":
                            n_cand = len(getattr(pipeline.retriever, "last_candidates", []))
                            st.write(f"LLM re-ranking — kept **{len(hits)}** of {n_cand} candidates")
                        else:
                            st.write(f"{len(hits)} documents passed the distance cut-off")
                        st.write("Writing the answer…")
                        result = pipeline.answer(question, history=history, top_k=top_k, where=where, hits=hits)
                        result.seconds = time.time() - started
                        status.update(label=f"Done in {result.seconds:.1f}s · " +
                                      (f"{len(hits)} source{'s' if len(hits) != 1 else ''}"
                                       if hits else "no relevant sources"), state="complete")
                    except Exception as exc:
                        error = explain_error(exc)
                        status.update(label="Failed", state="error")
                if error:
                    st.error(error, icon=":material/error:")
                    st.session_state.messages += [{"role": "user", "content": question, "failed": True},
                                                  {"role": "assistant", "content": error, "error": True}]
                else:
                    if not result.hits and active_filters:
                        st.info("Nothing matched the active metadata filters — try clearing them in the sidebar.",
                                icon=":material/tune:")
                    st.markdown(result.answer)
                    st.caption(f"{MODES[result.strategy]} · {result.seconds:.1f}s")
                    render_sources(result.hits, result.grades, result.candidates, expanded=True)
                    if show_prompt:
                        with st.expander("Prompt", icon=":material/code:"):
                            st.json(result.prompt)
                    st.session_state.messages += [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": result.answer, "result": result},
                    ]

# ---------------------------------------------------------------- side-by-side comparison
with tab_compare:
    label("Side by side")
    st.markdown('<div class="lede">Run the <b>same question</b> through both retrieval pipelines and see which '
                'documents each one puts into the LLM context.</div>', unsafe_allow_html=True)
    picked = st.selectbox("Example", ["—"] + COMPARE_EXAMPLES, label_visibility="collapsed")
    cq = st.text_input("Question", value="" if picked == "—" else picked,
                       placeholder="Type a question or pick an example above")
    with_answers = st.checkbox("Also generate both answers with the LLM", value=False)
    if st.button("Compare", type="primary", icon=":material/arrow_forward:"):
        if not cq.strip():
            st.warning("Type a question or pick an example first.", icon=":material/edit:")
        else:
            out = {}
            try:
                with st.spinner("Running both pipelines…"):
                    for name in ("baseline", "llm_rerank"):
                        p = get_pipeline(name)
                        t0 = time.time()
                        if with_answers:
                            r = p.answer(cq.strip(), top_k=top_k, where=where)
                            out[name] = (r.hits, r.grades, r.candidates, r.answer, time.time() - t0)
                        else:
                            hits = p.retrieve(cq.strip(), top_k=top_k, where=where)
                            out[name] = (hits, dict(getattr(p.retriever, "last_grades", {})),
                                         list(getattr(p.retriever, "last_candidates", [])), None, time.time() - t0)
            except Exception as exc:
                st.error(explain_error(exc), icon=":material/error:")
            if len(out) == 2:
                nb, na = len(out["baseline"][0]), len(out["llm_rerank"][0])
                base_ids = [h.metadata["source_id"] for h in out["baseline"][0]]
                adv_ids = [h.metadata["source_id"] for h in out["llm_rerank"][0]]
                removed = [i for i in base_ids if i not in adv_ids]
                added = [i for i in adv_ids if i not in base_ids]
                plural = lambda n, w: f"<b>{n}</b> {w}{'s' if n != 1 else ''}"
                if na == 0 and nb > 0:
                    verdict = (f"Baseline sends {plural(nb, 'document')} to the LLM, but the re-ranker found none of "
                               "them relevant — the advanced system answers honestly that the knowledge base has no "
                               "information.")
                elif removed or added:
                    parts = []
                    if removed:
                        parts.append(f"removed {plural(len(removed), 'irrelevant document')}")
                    if added:
                        parts.append(f"brought in {plural(len(added), 'relevant document')} the baseline cut off")
                    verdict = ("The re-ranker " + " and ".join(parts) +
                               " — the LLM gets a cleaner context, ordered by relevance.")
                else:
                    verdict = "Both pipelines agree on the documents here; re-ranking confirms the baseline result."
                st.markdown(f'<div class="verdict"><span class="k">What changed</span>{verdict}</div>',
                            unsafe_allow_html=True)
                left, right = st.columns(2, gap="large")
                for col, name in ((left, "baseline"), (right, "llm_rerank")):
                    hits, grades, cands, answer, secs = out[name]
                    with col:
                        adv = name == "llm_rerank"
                        st.markdown(f'<div class="col-h{" adv" if adv else ""}">{"Advanced" if adv else "Baseline"}'
                                    f'</div><div class="col-sub">'
                                    f'{"Module 4 · LLM re-ranking" if adv else "Module 3 · vector search"}</div>',
                                    unsafe_allow_html=True)
                        st.metric("Documents in context", len(hits), help=f"retrieval{' + answer' if answer else ''}: "
                                                                          f"{secs:.1f}s")
                        if answer:
                            st.info(answer)
                        if not hits:
                            st.markdown('<div class="empty">Empty context → honest “no information”.</div>',
                                        unsafe_allow_html=True)
                        for n, h in enumerate(hits, 1):
                            st.markdown(source_card(h, n, grades.get(h.metadata["source_id"]), text=False),
                                        unsafe_allow_html=True)
                        render_dropped(cands, hits, grades)

# ---------------------------------------------------------------- evaluation dashboard
with tab_eval:
    def load(name):
        f = RESULTS / f"{name}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def mean_of(rows, key, in_scope=True):
        vals = [r["scores"][key] for r in rows if bool(r["gold"]) == in_scope and key in r["scores"]]
        return sum(vals) / len(vals) if vals else 0.0

    base, adv = load("baseline"), load("llm_rerank")
    if not base or not adv:
        st.info("Run `python -m eval.run_eval --strategy baseline` and `--strategy llm_rerank` first.")
    else:
        label("Measured on 68 labelled questions")
        k = st.select_slider("Context size (top_k)", options=list(base["runs"]), value="4")
        b, a = base["runs"][k]["rows"], adv["runs"][k]["rows"]
        c1, c2, c3, c4 = st.columns(4)
        for col, title, key, scope in ((c1, "Context Precision", "precision", True),
                                       (c2, "Out-of-scope rejection", "rejected", False),
                                       (c3, "Context Recall", "recall", True),
                                       (c4, "Complete context", "complete", True)):
            bv, av = mean_of(b, key, scope), mean_of(a, key, scope)
            col.metric(title, f"{av:.2f}", f"{(av / bv - 1) * 100:+.0f}% vs {bv:.2f}" if bv else "")
        # acceptance check: relative gain of the primary metric with a paired-bootstrap 95% CI
        a_by_id = {r["id"]: r for r in a}
        pairs = [(r["scores"]["precision"], a_by_id[r["id"]]["scores"]["precision"])
                 for r in b if r["gold"] and r["id"] in a_by_id]
        if pairs:
            pb, pa = mean_of(b, "precision"), mean_of(a, "precision")
            lo, hi = paired_bootstrap_gain([x for x, _ in pairs], [y for _, y in pairs])
            gain = pa / pb - 1 if pb else 0.0
            ok = lo >= 0.30
            st.markdown(
                f'<div class="verdict{"" if ok else " warn"}"><span class="k">'
                f'{"Acceptance criterion met · ≥ +30%" if ok else "Acceptance criterion · ≥ +30%"}</span>'
                f'Context Precision at top_k={k}: <b>{gain:+.1%}</b>, 95% CI of the gain '
                f'<b>{lo:+.1%} … {hi:+.1%}</b> (paired bootstrap)'
                + (" — even the lower bound clears the threshold." if ok else
                   " — the lower bound is below 30% at this context size; top_k=4 is the operating point.")
                + ' Run-to-run fluctuation of the re-ranker (top_k=4, 3 runs): ±0.002.</div>', unsafe_allow_html=True)
        st.caption("Test set: 58 in-scope questions (EN/RU/KZ; simple, paraphrased, multi-source) + "
                   "10 out-of-scope questions. Primary metrics: Context Precision and OOS rejection.")

        groups = [("lang", "en", "English"), ("lang", "ru", "Russian"), ("lang", "kk", "Kazakh"),
                  ("type", "simple", "Simple"), ("type", "paraphrase", "Paraphrased"), ("type", "multi", "Multi-source")]
        long = pd.DataFrame(
            [{"Condition": lab, "System": sys_name, "Precision": mean_of([r for r in rows if r[f] == v], "precision")}
             for f, v, lab in groups
             for sys_name, rows in (("Baseline (Module 3)", b), ("Advanced (Module 4)", a))])
        st.write("")
        label("Context Precision by condition")
        chart = (
            alt.Chart(long)
            .mark_bar(height=13)
            .encode(
                y=alt.Y("Condition:N", sort=[g[2] for g in groups], title=None),
                yOffset=alt.YOffset("System:N", sort=["Baseline (Module 3)", "Advanced (Module 4)"]),
                x=alt.X("Precision:Q", scale=alt.Scale(domain=[0, 1]), title="Context Precision"),
                color=alt.Color("System:N", sort=["Baseline (Module 3)", "Advanced (Module 4)"],
                                scale=alt.Scale(domain=["Baseline (Module 3)", "Advanced (Module 4)"],
                                                range=["#CFC8BC", ACCENT]),
                                legend=alt.Legend(orient="top", title=None, symbolType="square")),
                tooltip=["Condition", "System", alt.Tooltip("Precision:Q", format=".2f")],
            )
            .properties(height=340)
            .configure_axis(labelFont="Inter", titleFont="Inter", labelColor=MUTED, titleColor=MUTED,
                            gridColor="#EEEAE3", domainColor=LINE, tickColor=LINE, labelFontSize=12)
            .configure_legend(labelFont="Inter", labelColor=INK, labelFontSize=12)
            .configure_view(stroke=None)
        )
        st.altair_chart(chart, use_container_width=True)

        trend = pd.DataFrame(
            {"Baseline precision": [mean_of(base["runs"][x]["rows"], "precision") for x in base["runs"]],
             "Advanced precision": [mean_of(adv["runs"][x]["rows"], "precision") for x in base["runs"]],
             "Baseline recall": [mean_of(base["runs"][x]["rows"], "recall") for x in base["runs"]],
             "Advanced recall": [mean_of(adv["runs"][x]["rows"], "recall") for x in base["runs"]]},
            index=[f"top_k={x}" for x in base["runs"]])
        label("Precision and recall across context sizes")
        st.dataframe(trend.style.format("{:.3f}"), use_container_width=True)

        extra_l, extra_r = st.columns(2)
        for col, name in ((extra_l, "stability"), (extra_r, "answers")):
            f = RESULTS / f"{name}.md"
            if f.exists():
                with col.expander("Run-to-run stability of the re-ranker" if name == "stability"
                                  else "End-to-end answer quality (LLM-as-judge)",
                                  icon=":material/autorenew:" if name == "stability" else ":material/fact_check:"):
                    st.markdown(f.read_text(encoding="utf-8").split("\n", 1)[1])

        report = PROJECT_ROOT / "REPORT.md"
        if report.exists():
            with st.expander("Full report (REPORT.md)", icon=":material/description:"):
                st.markdown(report.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- footer
st.markdown(
    f"""<div class="footer"><div class="cols">
<div><span>Knowledge base</span>31 places · {n_vectors} chunks · EN / RU / KZ questions</div>
<div><span>Retrieval</span>ChromaDB (HNSW, cosine) + LLM re-ranking</div>
<div><span>Models</span>{html.escape(settings.chat_model)} · {html.escape(settings.embedding_model)}</div>
<div><span>Course</span>EPAM · GenAI for Software Development · Module 4</div>
</div>
<div class="big">Steppe Guide</div>
<div class="fine">Answers come only from the curated knowledge base · Dariya Moldash</div></div>""",
    unsafe_allow_html=True,
)
