"""Streamlit web UI for the Steppe Guide RAG assistant (Module 4: Advanced RAG).  Run:  streamlit run app.py"""
import html
import json
import re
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
# the language switch changes the suggested questions and the placeholder; the assistant itself
# always answers in the language of the question
EXAMPLES = {
    "EN": ["Plan a 2-day trip from Almaty to see canyons and mountain lakes.", "Can I swim in Big Almaty Lake?",
           "What to see in Astana in winter?"],
    "RU": ["Что попробовать из национальной кухни?", "Можно ли купаться на Большом Алматинском озере?",
           "Что посмотреть в Астане зимой?"],
    "KZ": ["Үлкен Алматы көлінде шомылуға бола ма?", "Қыста Астанада не көруге болады?",
           "Алматыдан Шарын шатқалына қалай баруға болады?"],
}
PLACEHOLDER = {"EN": "Ask in English, русский or қазақша…", "RU": "Спросите по-русски, in English или қазақша…",
               "KZ": "Қазақша, по-русски немесе in English сұраңыз…"}
COMPARE_EXAMPLES = [
    "Can I swim in Big Almaty Lake?",
    "Как приготовить борщ?",
    "What is the best time to visit Lake Issyk-Kul in Kyrgyzstan?",
    "Үлкен Алматы көлінде шомылуға бола ма?",
    "Plan a 2-day trip from Almaty to see canyons and mountain lakes.",
]
MODES = {"llm_rerank": "Advanced — LLM re-ranking (Module 4)", "baseline": "Baseline — vector search (Module 3)"}
RESULTS = PROJECT_ROOT / "eval" / "results"

INK, MUTED, LINE, PAPER, SAND, ACCENT, OCHRE = ("#1C1A17", "#6B655B", "#D6CEBE", "#FAF8F2", "#DDD4C1",
                                                "#A4472A", "#B8902A")
SERIF = "'Source Serif 4', 'Source Serif Pro', Georgia, 'Times New Roman', serif"
MONO = "'IBM Plex Mono', 'SFMono-Regular', Menlo, monospace"
TILE_BG = {"nature": "#DCD3BF", "city": "#D7D2C8", "sight": "#E0D5C0", "history": "#D9CDB8", "food": "#E2D2BC",
           "culture": "#DED0BF", "practical": "#D8D4C9"}

st.set_page_config(page_title="Steppe Guide · Advanced RAG", page_icon=":material/landscape:", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {{font-family: 'Inter', -apple-system, Arial, sans-serif;}}
.block-container {{padding-top: 1.6rem; max-width: 1240px;}}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {{display: none;}}
.serif {{font-family: {SERIF};}}
.mono, .label {{font-family: {MONO};}}
.label {{font-size: .74rem; letter-spacing: .06em; text-transform: uppercase; color: {MUTED}; margin: 0 0 8px 0;}}
a {{color: {INK};}}

/* ---- header */
.brand {{display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap;}}
.brand b {{font-family: {SERIF}; font-size: 1.55rem; font-weight: 600; color: {INK}; letter-spacing: -.01em;}}
.brand span {{font-family: {MONO}; font-size: .74rem; color: {MUTED};}}
.st-key-lang {{display: flex; justify-content: flex-end;}}
.st-key-lang [role="radiogroup"] {{gap: 0; border: 1px solid {LINE}; border-radius: 6px; overflow: hidden;
                                   display: inline-flex; flex-wrap: nowrap; background: {PAPER};}}
.st-key-lang [role="radiogroup"] label {{margin: 0; padding: 7px 14px; cursor: pointer;}}
.st-key-lang [role="radiogroup"] label > div:first-child {{display: none;}}
.st-key-lang [role="radiogroup"] label p {{font-family: {MONO}; font-size: .78rem; font-weight: 500;}}
.st-key-lang [role="radiogroup"] label:has(input:checked) {{background: {INK};}}
.st-key-lang [role="radiogroup"] label:has(input:checked) p {{color: #fff;}}
[data-testid="stPopover"] button {{border-radius: 6px; border: 1px solid {LINE}; background: {PAPER};}}

/* ---- navigation tabs (pulled up into the header row on wide screens) */
.stTabs [data-baseweb="tab-list"] {{justify-content: center; gap: 34px; border-bottom: none; margin-top: -54px;
                                    pointer-events: none;}}
.stTabs [data-baseweb="tab"] {{pointer-events: auto; font-size: .95rem; color: {MUTED}; padding: 10px 2px;}}
.stTabs [aria-selected="true"] {{color: {INK}; font-weight: 500;}}
.stTabs [data-baseweb="tab-highlight"] {{background: {INK}; height: 2px;}}
.stTabs [data-baseweb="tab-border"] {{display: none;}}
@media (max-width: 1000px) {{ .stTabs [data-baseweb="tab-list"] {{margin-top: 4px; justify-content: flex-start;}} }}

/* ---- hero */
.hero h1 {{font-family: {SERIF}; font-weight: 400; color: {INK}; font-size: clamp(1.9rem, 3.1vw, 2.7rem);
           line-height: 1.12; letter-spacing: -.015em; margin: 26px 0 18px 0; padding: 0;}}
.hero p {{font-size: 1.06rem; color: #3F3A33; line-height: 1.6; max-width: 640px; margin: 0;}}
.landscape {{display: block; width: 100%; height: 180px; border-radius: 2px; margin-top: 30px;}}
.cap {{font-family: {MONO}; font-size: .72rem; color: {MUTED}; margin-top: 8px;}}
.rule {{border-top: 1px solid {INK}; margin: 36px 0 30px 0;}}

/* ---- conversation */
.ububble {{background: {SAND}; color: {INK}; padding: 13px 18px; border-radius: 4px; max-width: 78%;
           margin: 4px 0 26px auto; width: fit-content; font-size: 1rem; line-height: 1.45;}}
.ameta {{font-family: {MONO}; font-size: .74rem; color: {MUTED}; letter-spacing: .02em; margin-bottom: 4px;}}
[class*="st-key-ans"] {{max-width: 760px;}}
[class*="st-key-ans"] p, [class*="st-key-ans"] li {{font-size: 1.01rem; line-height: 1.62; color: #2A2620;}}
[class*="st-key-ans"] h1, [class*="st-key-ans"] h2, [class*="st-key-ans"] h3, [class*="st-key-ans"] h4 {{
  font-family: {SERIF}; font-weight: 400; color: {INK}; letter-spacing: -.01em; padding: 0;}}
[class*="st-key-ans"] h1, [class*="st-key-ans"] h2 {{font-size: 1.75rem; margin: 8px 0 10px 0;}}
[class*="st-key-ans"] h3, [class*="st-key-ans"] h4 {{font-size: 1.32rem; margin: 18px 0 6px 0;}}
[class*="st-key-ans"] strong {{font-weight: 600; color: {INK};}}
[class*="st-key-ans"] ol {{list-style: none; counter-reset: step; padding-left: 0;}}
[class*="st-key-ans"] ol > li {{counter-increment: step; position: relative; padding-left: 70px; margin: 16px 0;}}
[class*="st-key-ans"] ol > li:before {{content: counter(step); position: absolute; left: 4px; top: -8px;
  font-family: {SERIF}; font-size: 2.3rem; color: {ACCENT}; line-height: 1;}}
[class*="st-key-ans"] ul {{padding-left: 1.1rem;}}
[class*="st-key-ans"] ul li::marker {{color: {ACCENT};}}
sup.cite {{color: {ACCENT}; font-family: {MONO}; font-size: .66rem; margin-left: 2px; vertical-align: super;}}
.tiles {{display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 16px; max-width: 760px;
         margin: 4px 0 34px 0;}}
.tile .ph {{height: 104px; border-radius: 3px; position: relative; overflow: hidden;}}
.tile .ph .pn {{position: absolute; left: 12px; bottom: 6px; font-family: {SERIF}; font-size: 2.2rem; color: rgba(28,26,23,.28);}}
.tile .ph .pc {{position: absolute; right: 10px; top: 9px; font-family: {MONO}; font-size: .64rem; letter-spacing: .06em;
                text-transform: uppercase; color: rgba(28,26,23,.55);}}
.tile .tt {{margin-top: 9px; font-size: .93rem;}}
.tile .tt i {{font-style: normal; color: {ACCENT}; margin-right: 4px;}}
.tile .tt u {{text-underline-offset: 3px; text-decoration-thickness: 1px;}}
.tile .ts {{font-size: .82rem; color: {MUTED}; margin-top: 2px;}}
.empty {{border-left: 2px solid {OCHRE}; background: {PAPER}; padding: 12px 16px; color: #5A4A1E; font-size: .92rem;
         max-width: 760px; margin: 10px 0 30px 0;}}
.welcome {{color: {MUTED}; font-size: .98rem; max-width: 620px; margin: 0 0 22px 0; line-height: 1.6;}}
.welcome b {{color: {INK}; font-weight: 500;}}
[data-testid="stStatusWidget"], [data-testid="stExpander"] details {{border-radius: 4px; border-color: {LINE};
                                                                     background: {PAPER};}}

/* ---- question box */
.qlabel {{font-weight: 500; font-size: .95rem; color: {INK}; margin: 8px 0 6px 0;}}
.st-key-askform [data-testid="stForm"] {{border: none; padding: 0;}}
.st-key-askform [data-baseweb="input"] {{border: 1px solid {INK} !important; border-radius: 6px; background: {PAPER};
                                         min-height: 54px;}}
.st-key-askform input, .st-key-askform [data-baseweb="base-input"] {{font-size: 1rem; padding-left: 16px;
  background: {PAPER} !important;}}
.st-key-askform [data-testid="stFormSubmitButton"] button {{min-height: 50px; border-radius: 4px; font-size: .98rem;}}
.st-key-askform [data-testid="InputInstructions"] {{display: none;}}
[class*="st-key-try"] button {{border: none; background: transparent; padding: 0; min-height: 0; text-align: left;
  justify-content: flex-start;}}
[class*="st-key-try"] button p {{text-decoration: underline; text-underline-offset: 3px; font-size: .9rem;}}
[class*="st-key-try"] button:hover p {{color: {ACCENT};}}
.trylabel {{color: {MUTED}; font-size: .9rem; padding-top: 2px;}}

/* ---- context panel */
[class*="st-key-ctxpanel"] {{border-left: 1px solid {LINE}; padding-left: 24px; min-height: 300px;}}
.ctx-sum {{font-size: .95rem; color: #3F3A33; line-height: 1.5; margin-bottom: 14px;}}
.ctx-row {{display: flex; justify-content: space-between; gap: 10px; padding: 9px 0;}}
.ctx-row .ct {{font-size: 1rem; color: {INK};}}
.ctx-row .cs {{font-size: .82rem; color: {MUTED}; margin-top: 2px;}}
.ctx-row .cg {{font-family: {MONO}; font-size: .84rem; color: {INK}; white-space: nowrap;}}
.ctx-row.drop .ct {{text-decoration: line-through; color: {MUTED};}}
.ctx-row.drop .cg {{color: {MUTED};}}
.ctx-steps {{counter-reset: s; margin: 0 0 6px 0;}}
.ctx-steps div {{counter-increment: s; position: relative; padding: 0 0 12px 30px; font-size: .9rem; color: #3F3A33;
                 line-height: 1.45;}}
.ctx-steps div:before {{content: counter(s); position: absolute; left: 0; top: -3px; font-family: {SERIF};
                        font-size: 1.4rem; color: {ACCENT};}}
.ctx-steps b {{color: {INK}; font-weight: 500;}}
.kv {{border-top: 1px solid {LINE}; margin-top: 18px; padding-top: 14px; font-family: {MONO}; font-size: .74rem;
      color: {MUTED}; display: grid; grid-template-columns: 64px 1fr; gap: 5px 8px;}}
.kv span:nth-child(even) {{color: #3F3A33;}}
[class*="st-key-ctxpanel"] [data-testid="stExpander"] details {{border: none; background: transparent;}}
[class*="st-key-ctxpanel"] [data-testid="stExpander"] summary {{padding-left: 0;}}
[class*="st-key-ctxpanel"] [data-testid="stExpander"] summary p {{text-decoration: underline; text-underline-offset: 3px;
                                                        font-size: .92rem;}}

/* ---- buttons */
.stButton button, [data-testid="stFormSubmitButton"] button {{border-radius: 4px;}}
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {{background: {INK};
  border-color: {INK}; color: #fff;}}
.stButton button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {{
  background: {ACCENT}; border-color: {ACCENT};}}

/* ---- compare & evaluation pages */
.page-h {{font-family: {SERIF}; font-weight: 400; font-size: clamp(1.9rem, 3.4vw, 2.6rem); color: {INK};
          line-height: 1.15; letter-spacing: -.015em; margin: 26px 0 10px 0;}}
.lede {{color: #3F3A33; font-size: 1.02rem; max-width: 640px; margin-bottom: 18px; line-height: 1.55;}}
.verdict {{border-left: 2px solid {ACCENT}; background: {PAPER}; padding: 14px 18px; margin: 12px 0 24px 0;
           color: {INK}; font-size: .95rem; line-height: 1.55;}}
.verdict.warn {{border-left-color: {OCHRE};}}
.verdict .k {{font-family: {MONO}; font-size: .72rem; letter-spacing: .04em; text-transform: uppercase;
              color: {ACCENT}; display: block; margin-bottom: 4px;}}
.col-h {{font-family: {SERIF}; font-size: 1.6rem; color: {INK};}}
.col-h.adv {{color: {ACCENT};}}
.col-sub {{font-family: {MONO}; font-size: .72rem; color: {MUTED}; margin-bottom: 10px;}}
.src {{border-top: 1px solid {LINE}; padding: 11px 0;}}
.src .t {{font-size: .98rem; color: {INK};}}
.src .m {{font-size: .8rem; color: {MUTED}; margin-top: 2px;}}
.src.drop .t {{text-decoration: line-through; color: {MUTED};}}
.src .g {{font-family: {MONO}; font-size: .76rem; color: {INK}; float: right;}}
.src.drop .g {{color: {MUTED};}}
div[data-testid="stMetric"] {{border: 1px solid {LINE}; border-radius: 4px; padding: 14px 16px; background: {PAPER};}}
[data-testid="stMetricLabel"] p {{font-family: {MONO}; font-size: .72rem !important; text-transform: uppercase;
                                  color: {MUTED};}}
[data-testid="stMetricValue"] {{font-family: {SERIF};}}
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div,
[data-testid="stMetricDelta"] div {{white-space: normal !important; overflow: visible !important;
                                    text-overflow: clip !important;}}
.diag {{border: 1px solid {INK}; background: {PAPER}; padding: 22px 26px; margin: 20px 0;}}
.diag h3 {{font-family: {SERIF}; font-weight: 400; margin: 0 0 8px 0; padding: 0;}}

/* ---- footer */
.footer {{border-top: 1px solid {LINE}; margin-top: 56px; padding: 18px 0 26px 0; display: flex; flex-wrap: wrap;
          justify-content: space-between; gap: 10px; font-size: .84rem; color: {MUTED};}}
</style>
""",
    unsafe_allow_html=True,
)

LANDSCAPE_SVG = f"""<svg class="landscape" viewBox="0 0 640 360" preserveAspectRatio="xMidYMid slice"
 xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Illustration: Tian Shan peaks above Charyn Canyon">
<rect width="640" height="360" fill="#E7DFCF"/>
<circle cx="500" cy="92" r="30" fill="#E2C9A6"/>
<path d="M0 190 L70 128 L120 160 L200 82 L270 150 L330 112 L400 168 L470 96 L540 146 L600 110 L640 132 L640 360 L0 360Z" fill="#AFB3AD"/>
<path d="M200 82 L222 100 L211 102 L200 95 L188 104 L180 98Z M470 96 L490 112 L480 114 L470 108 L460 116 L452 110Z" fill="#F7F4EC"/>
<path d="M0 222 L110 186 L240 206 L360 178 L480 202 L640 176 L640 360 L0 360Z" fill="#858D88"/>
<path d="M0 268 L0 232 L60 232 L72 216 L160 216 L174 238 L270 238 L280 212 L380 212 L394 240 L470 240 L480 222 L560 222 L572 244 L640 244 L640 268Z" fill="{ACCENT}"/>
<path d="M0 282 L0 258 L100 258 L112 246 L210 246 L222 262 L330 262 L342 250 L450 250 L462 266 L560 266 L572 254 L640 254 L640 282Z" fill="#7E3A22"/>
<path d="M0 360 L0 288 C160 276 320 296 480 284 C560 278 600 290 640 284 L640 360Z" fill="#D5BD88"/>
<path d="M0 360 L0 316 C200 304 400 324 640 310 L640 360Z" fill="#C3A56C"/>
</svg>"""


@st.cache_resource
def get_pipeline(strategy: str) -> RagPipeline:
    return RagPipeline(strategy=strategy)


def label(text: str) -> None:
    st.markdown(f'<div class="label">{html.escape(text)}</div>', unsafe_allow_html=True)


CITE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\](?!\()")


def format_answer(text: str) -> str:
    """Markdown answer from the LLM -> same markdown with [n] citations shown as small superscripts."""
    return CITE.sub(r'<sup class="cite">[\1]</sup>', text.replace("<", "&lt;"))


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


def source_tiles(hits) -> str:
    if not hits:
        return ('<div class="empty">No relevant notes in the knowledge base — the guide says so honestly '
                'instead of guessing.</div>')
    tiles = []
    for n, h in enumerate(hits, 1):
        m = h.metadata
        excerpt = html.escape(h.text.split("\n", 1)[-1][:300], quote=True)
        tiles.append(
            f'<div class="tile" title="{excerpt}"><div class="ph" style="background:{TILE_BG.get(m["category"], SAND)}">'
            f'<span class="pn">{n}</span><span class="pc">{html.escape(m["category"])}</span></div>'
            f'<div class="tt"><i>{n}</i><u>{html.escape(m["title"])}</u></div>'
            f'<div class="ts">{html.escape(m["region"])} · {html.escape(m["category"])}</div></div>')
    return '<div class="label" style="margin-top:22px">Sources</div><div class="tiles">' + "".join(tiles) + "</div>"


def render_answer(result, idx) -> None:
    n = len(result.hits)
    st.markdown(
        f'<div class="ameta">ANSWER · {n} note{"s" if n != 1 else ""} used · '
        f'{"re-ranked" if result.strategy == "llm_rerank" else "baseline"} · {result.seconds:.1f}s</div>',
        unsafe_allow_html=True)
    with st.container(key=f"ans{idx}"):
        st.markdown(format_answer(result.answer), unsafe_allow_html=True)
    st.markdown(source_tiles(result.hits), unsafe_allow_html=True)


def context_rows(result) -> str:
    """Rows for the 'In the context' panel: every candidate with its LLM grade, kept or dropped."""
    kept = {h.metadata["source_id"] for h in result.hits}
    rows = []
    if result.strategy == "llm_rerank" and result.candidates:
        cands = sorted(result.candidates,
                       key=lambda c: (-result.grades.get(c.metadata["source_id"], 0), c.distance))
        for c in cands:
            sid, m = c.metadata["source_id"], c.metadata
            is_kept = sid in kept
            rows.append(
                f'<div class="ctx-row{"" if is_kept else " drop"}"><div><div class="ct">{html.escape(m["title"])}</div>'
                f'<div class="cs">chunk {m.get("chunk", 0) + 1:02d} · distance {c.distance:.2f} · '
                f'{"kept" if is_kept else "dropped"}</div></div>'
                f'<div class="cg">{result.grades.get(sid, 0)}/3</div></div>')
    else:
        for h in result.hits:
            m = h.metadata
            rows.append(f'<div class="ctx-row"><div><div class="ct">{html.escape(m["title"])}</div>'
                        f'<div class="cs">chunk {m.get("chunk", 0) + 1:02d} · kept</div></div>'
                        f'<div class="cg">{h.distance:.2f}</div></div>')
    return "".join(rows)


def render_compare_list(hits, grades, cands) -> None:
    kept = {h.metadata["source_id"] for h in hits}
    for n, h in enumerate(hits, 1):
        g = grades.get(h.metadata["source_id"])
        st.markdown(f'<div class="src"><span class="g">{"" if g is None else f"{g}/3"}</span>'
                    f'<div class="t">{n}. {html.escape(h.metadata["title"])}</div>'
                    f'<div class="m">{html.escape(h.metadata["region"])} · {h.metadata["category"]} · '
                    f'distance {h.distance:.2f}</div></div>', unsafe_allow_html=True)
    dropped = [c for c in cands if c.metadata["source_id"] not in kept]
    if dropped:
        st.markdown(f'<div class="label" style="margin-top:16px">Dropped by the re-ranker · {len(dropped)}</div>',
                    unsafe_allow_html=True)
        for c in dropped:
            st.markdown(f'<div class="src drop"><span class="g">{grades.get(c.metadata["source_id"], 0)}/3</span>'
                        f'<div class="t">{html.escape(c.metadata["title"])}</div>'
                        f'<div class="m">{html.escape(c.metadata["region"])} · distance {c.distance:.2f}</div></div>',
                        unsafe_allow_html=True)


# ---------------------------------------------------------------- header: brand · language · settings
if "messages" not in st.session_state:
    st.session_state.messages = []
    if st.query_params.get("q"):  # shareable links: ?q=your+question
        st.session_state.pending = st.query_params["q"]

h_left, h_right = st.columns([5, 2.6], vertical_alignment="center")
h_left.markdown('<div class="brand"><b>Steppe Guide</b><span>43.24° N · 76.89° E</span></div>',
                unsafe_allow_html=True)
with h_right:
    r1, r2 = st.columns([1.15, 1], vertical_alignment="center")
    with r1:
        lang = st.radio("Language", ["EN", "RU", "KZ"], horizontal=True, key="lang", label_visibility="collapsed")
    with r2:
        with st.popover("Settings", icon=":material/tune:", use_container_width=True):
            st.markdown('<div class="label">Retrieval</div>', unsafe_allow_html=True)
            mode = st.radio("Mode", list(MODES), format_func=MODES.get,
                            index=list(MODES).index(settings.retrieval_strategy), label_visibility="collapsed")
            top_k = st.slider("Max documents in context (top-k)", 1, 8, settings.top_k)
            st.markdown('<div class="label" style="margin-top:10px">Metadata filters</div>', unsafe_allow_html=True)
            region = st.selectbox("Region", ["Any"] + REGIONS)
            category = st.selectbox("Category", ["Any"] + CATEGORIES)
            season = st.selectbox("Season", ["Any"] + SEASONS)
            if st.button("Clear chat", icon=":material/delete:", use_container_width=True):
                st.session_state.messages = []

where = build_where(None if region == "Any" else region, None if category == "Any" else category,
                    None if season == "Any" else season)
active_filters = [v for v in (region, category, season) if v != "Any"]

tab_chat, tab_compare, tab_eval = st.tabs(["Ask", "Compare pipelines", "Evaluation"])

try:
    pipeline = get_pipeline(mode)
    n_vectors = pipeline.store.count()
except Exception as exc:  # DB down or key missing -> tell the user exactly how to fix it
    st.markdown(
        f"""<div class="diag"><h3>The guide can't start yet</h3>
{html.escape(explain_error(exc))}<br><br>
Most often ChromaDB is not running. Start it in a separate terminal, then press Retry:<br>
<code>./scripts/start_db.sh</code><br>
<span class="mono" style="color:{MUTED};font-size:.78rem">expected at {settings.chroma_host}:{settings.chroma_port}</span></div>""",
        unsafe_allow_html=True)
    if st.button("Retry", icon=":material/refresh:", type="primary"):
        st.cache_resource.clear()
        st.rerun()
    st.stop()

if n_vectors == 0:
    st.warning("The knowledge base is empty. Load the documents once with `python -m src.ingest --reset`, "
               "then reload the page.", icon=":material/inventory_2:")
    st.stop()

def render_panel() -> None:
    """Right-hand 'In the context' panel for the latest answer (or how-it-works before the first question)."""
    last = next((m["result"] for m in reversed(st.session_state.messages) if m.get("result")), None)
    label("In the context")
    if last is None:
        st.markdown(
            """<div class="ctx-sum">How the advanced mode picks what the model reads:</div>
<div class="ctx-steps">
<div><b>Wide search.</b> Vector search pulls up to 8 candidate notes so nothing relevant is missed.</div>
<div><b>LLM grading.</b> The LLM grades every candidate 0–3 for this exact question, in any language.</div>
<div><b>Keep only relevant.</b> Grades below 2 are dropped — an empty context means an honest “no information”.</div>
<div><b>Grounded answer.</b> The answer cites the kept notes as [1], [2].</div></div>""",
            unsafe_allow_html=True)
    else:
        if last.strategy == "llm_rerank":
            summary = (f"{len(last.candidates)} notes found by vector search, {len(last.hits)} kept after "
                       "the LLM graded them 0–3.")
        else:
            summary = f"{len(last.hits)} notes passed the distance cut-off — baseline mode has no re-ranking."
        st.markdown(f'<div class="ctx-sum">{summary}</div>{context_rows(last)}', unsafe_allow_html=True)
        with st.expander("Show the prompt sent to the LLM"):
            st.json(last.prompt)
    filt = f'<span>Filter</span><span>{html.escape(" · ".join(active_filters))}</span>' if active_filters else ""
    st.markdown(
        f'<div class="kv"><span>Mode</span><span>{"advanced" if mode == "llm_rerank" else "baseline"} · '
        f'top-k {top_k}</span><span>LLM</span><span>{html.escape(settings.chat_model)}</span>'
        f'<span>Embed</span><span>{html.escape(settings.embedding_model)}</span>{filt}</div>',
        unsafe_allow_html=True)


# ---------------------------------------------------------------- Ask
with tab_chat:
    hero_l, hero_r = st.columns([2.7, 1], gap="large")
    hero_l.markdown(
        f"""<div class="hero"><h1>Ask about Kazakhstan.<br>Every answer shows where it came from.</h1>
<p>31 places, {n_vectors} hand-checked notes — canyons, lakes, cities, food and rules. If the notes don't cover it,
the guide says so instead of guessing.</p></div>""", unsafe_allow_html=True)
    hero_r.markdown(f'{LANDSCAPE_SVG}<div class="cap">Tian Shan · Charyn Canyon · Almaty region</div>',
                    unsafe_allow_html=True)
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    main, side = st.columns([2.45, 1], gap="large")
    with main:
        conv = st.container()
        st.markdown('<div class="qlabel">Your question</div>', unsafe_allow_html=True)
        with st.container(key="askform"):
            with st.form("ask", clear_on_submit=True, border=False):
                f1, f2 = st.columns([7, 1], vertical_alignment="bottom")
                typed = f1.text_input("Your question", placeholder=PLACEHOLDER[lang], max_chars=1000,
                                      label_visibility="collapsed")
                sent = f2.form_submit_button("Ask", type="primary", use_container_width=True)
        examples = EXAMPLES[lang]
        t0c, *tcols = st.columns([0.35] + [len(e) / 30 + 1 for e in examples], vertical_alignment="center")
        t0c.markdown('<div class="trylabel">Try:</div>', unsafe_allow_html=True)
        for j, (col, ex) in enumerate(zip(tcols, examples)):
            if col.button(ex, key=f"try{j}"):
                st.session_state.pending = ex
                st.rerun()

    question = typed.strip() if sent and typed and typed.strip() else st.session_state.pop("pending", None)

    side_slot = side.empty()  # keeps the panel visible while a new answer is being produced
    if question:
        with side_slot.container(key="ctxpanel_prev"):
            render_panel()

    with conv:
        if not st.session_state.messages and not question:
            st.markdown('<div class="welcome">No question yet. Type one below or pick an example — '
                        'in <b>English</b>, <b>русский</b> or <b>қазақша</b>. The panel on the right will show '
                        'which notes the guide used and which it threw away.</div>', unsafe_allow_html=True)
        for i, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                st.markdown(f'<div class="ububble">{html.escape(msg["content"])}</div>', unsafe_allow_html=True)
            elif msg.get("error"):
                st.error(msg["content"], icon=":material/error:")
            else:
                render_answer(msg["result"], i)

        if question:
            history = [{"role": m["role"], "content": m["content"]}
                       for m in st.session_state.messages if not (m.get("error") or m.get("failed"))]
            st.markdown(f'<div class="ububble">{html.escape(question)}</div>', unsafe_allow_html=True)
            started = time.time()
            result, error = None, None
            with st.status("Searching the notes…", expanded=False) as status:
                try:
                    st.write("Vector search" + (" — wide pool of candidates" if mode == "llm_rerank" else ""))
                    hits = pipeline.retrieve(question, top_k=top_k, where=where)
                    if mode == "llm_rerank":
                        n_cand = len(getattr(pipeline.retriever, "last_candidates", []))
                        st.write(f"LLM re-ranking — kept **{len(hits)}** of {n_cand} candidates")
                    else:
                        st.write(f"{len(hits)} notes passed the distance cut-off")
                    st.write("Writing the answer…")
                    result = pipeline.answer(question, history=history, top_k=top_k, where=where, hits=hits)
                    result.seconds = time.time() - started
                    status.update(label=f"Done in {result.seconds:.1f}s · " +
                                  (f"{len(hits)} note{'s' if len(hits) != 1 else ''}" if hits else "no relevant notes"),
                                  state="complete")
                except Exception as exc:
                    error = explain_error(exc)
                    status.update(label="Failed", state="error")
            if error:
                st.error(error, icon=":material/error:")
                st.session_state.messages += [{"role": "user", "content": question, "failed": True},
                                              {"role": "assistant", "content": error, "error": True}]
            else:
                if not result.hits and active_filters:
                    st.info("Nothing matched the active metadata filters — clear them in Settings.",
                            icon=":material/tune:")
                st.session_state.messages += [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": result.answer, "result": result},
                ]
                render_answer(result, len(st.session_state.messages) - 1)

    with side_slot.container(key="ctxpanel_final"):
        render_panel()

# ---------------------------------------------------------------- Compare pipelines
with tab_compare:
    st.markdown('<div class="page-h">Same question, two pipelines.</div>'
                '<div class="lede">Run one question through the Module 3 baseline and the Module 4 re-ranker and see '
                'which notes each one puts into the model\'s context.</div>', unsafe_allow_html=True)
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
                    verdict = (f"Baseline sends {plural(nb, 'note')} to the LLM, but the re-ranker found none of "
                               "them relevant — the advanced guide answers honestly that the knowledge base has no "
                               "information.")
                elif removed or added:
                    parts = []
                    if removed:
                        parts.append(f"removed {plural(len(removed), 'irrelevant note')}")
                    if added:
                        parts.append(f"brought in {plural(len(added), 'relevant note')} the baseline cut off")
                    verdict = ("The re-ranker " + " and ".join(parts) +
                               " — the model gets a cleaner context, ordered by relevance.")
                else:
                    verdict = "Both pipelines agree on the notes here; re-ranking confirms the baseline result."
                st.markdown(f'<div class="verdict"><span class="k">What changed</span>{verdict}</div>',
                            unsafe_allow_html=True)
                left, right = st.columns(2, gap="large")
                for col, name in ((left, "baseline"), (right, "llm_rerank")):
                    hits, grades, cands, answer, secs = out[name]
                    with col:
                        adv = name == "llm_rerank"
                        st.markdown(f'<div class="col-h{" adv" if adv else ""}">{"Advanced" if adv else "Baseline"}'
                                    f'</div><div class="col-sub">'
                                    f'{"module 4 · llm re-ranking" if adv else "module 3 · vector search"}</div>',
                                    unsafe_allow_html=True)
                        st.metric("Notes in context", len(hits), help=f"retrieval{' + answer' if answer else ''}: "
                                                                      f"{secs:.1f}s")
                        if answer:
                            with st.container(key=f"anscmp_{name}"):
                                st.markdown(format_answer(answer), unsafe_allow_html=True)
                        if not hits:
                            st.markdown('<div class="empty">Empty context → honest “no information”.</div>',
                                        unsafe_allow_html=True)
                        render_compare_list(hits, grades, cands)

# ---------------------------------------------------------------- Evaluation
with tab_eval:
    def load(name):
        f = RESULTS / f"{name}.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def mean_of(rows, key, in_scope=True):
        vals = [r["scores"][key] for r in rows if bool(r["gold"]) == in_scope and key in r["scores"]]
        return sum(vals) / len(vals) if vals else 0.0

    st.markdown('<div class="page-h">Did re-ranking help? Measured, not guessed.</div>'
                '<div class="lede">68 labelled questions in English, Russian and Kazakh — simple, paraphrased, '
                'multi-source and out-of-scope — run automatically through both pipelines.</div>',
                unsafe_allow_html=True)
    base, adv = load("baseline"), load("llm_rerank")
    if not base or not adv:
        st.info("Run `python -m eval.run_eval --strategy baseline` and `--strategy llm_rerank` first.")
    else:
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
                                                range=["#CBC2B1", ACCENT]),
                                legend=alt.Legend(orient="top", title=None, symbolType="square")),
                tooltip=["Condition", "System", alt.Tooltip("Precision:Q", format=".2f")],
            )
            .properties(height=340, background="transparent")
            .configure_axis(labelFont="Inter", titleFont="Inter", labelColor=MUTED, titleColor=MUTED,
                            gridColor="#E3DCCD", domainColor=LINE, tickColor=LINE, labelFontSize=12)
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
                                  else "End-to-end answer quality (LLM-as-judge)"):
                    st.markdown(f.read_text(encoding="utf-8").split("\n", 1)[1])

        report = PROJECT_ROOT / "REPORT.md"
        if report.exists():
            with st.expander("Full report (REPORT.md)"):
                st.markdown(report.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- footer
st.markdown('<div class="footer"><span>Answers come only from the curated knowledge base.</span>'
            '<span>EPAM · GenAI for Software Development · Module 4 · Dariya Moldash</span></div>',
            unsafe_allow_html=True)
