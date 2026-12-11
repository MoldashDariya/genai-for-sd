"""Streamlit web UI for the Steppe Guide RAG assistant (Module 4: Advanced RAG).  Run:  streamlit run app.py"""
import html
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, settings
from src.rag import RagPipeline, build_where

REGIONS = ["Almaty", "Akmola", "Turkistan", "Shymkent", "Mangystau", "Kyzylorda", "All Kazakhstan"]
CATEGORIES = ["city", "sight", "nature", "history", "food", "culture", "practical"]
SEASONS = ["spring", "summer", "autumn", "winter"]
EXAMPLES = [
    ("🏜️", "Plan a 2-day trip from Almaty to see canyons and mountain lakes"),
    ("🍲", "Что попробовать из национальной кухни и где купить еду на сувениры?"),
    ("🏊", "Can I swim in Big Almaty Lake?"),
    ("❄️", "What should I see in Astana in winter?"),
]
COMPARE_EXAMPLES = [
    "Can I swim in Big Almaty Lake?",
    "Как приготовить борщ?",
    "What is the best time to visit Lake Issyk-Kul in Kyrgyzstan?",
    "Үлкен Алматы көлінде шомылуға бола ма?",
    "Plan a 2-day trip from Almaty to see canyons and mountain lakes.",
]
MODES = {"llm_rerank": "✨ Advanced — LLM re-ranking (Module 4)", "baseline": "Baseline — vector search (Module 3)"}
RESULTS = PROJECT_ROOT / "eval" / "results"

st.set_page_config(page_title="Steppe Guide · Advanced RAG", page_icon="🏔️", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 3rem; max-width: 1200px;}
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2 {font-size: 1.25rem; margin-top: .6rem;}
[data-testid="stChatMessage"] h3, [data-testid="stChatMessage"] h4 {font-size: 1.08rem; margin-top: .5rem;}
.hero {background: linear-gradient(120deg, #0E7C86 0%, #2A9D8F 45%, #E9C46A 100%);
       border-radius: 18px; padding: 26px 30px; color: white; margin-bottom: 18px;
       box-shadow: 0 8px 24px rgba(14,124,134,.18);}
.hero h1 {color: white; margin: 0; font-size: 2.1rem; letter-spacing: -.5px;}
.hero p {margin: 6px 0 0 0; opacity: .95; font-size: 1.02rem;}
.chips {margin-top: 12px;}
.chip {display: inline-block; background: rgba(255,255,255,.2); border: 1px solid rgba(255,255,255,.35);
       border-radius: 999px; padding: 3px 12px; margin: 0 6px 6px 0; font-size: .82rem;}
.src {background: white; border: 1px solid #E6DFD3; border-left: 5px solid #2A9D8F; border-radius: 12px;
      padding: 10px 14px; margin: 8px 0; box-shadow: 0 1px 3px rgba(0,0,0,.04);}
.src.g2 {border-left-color: #E9C46A;}
.src.drop {border-left-color: #C9C2B6; opacity: .62;}
.src .t {font-weight: 650; color: #1F2A33;}
.src .m {color: #6B7680; font-size: .82rem;}
.src .x {color: #3A4650; font-size: .88rem; margin-top: 6px; line-height: 1.45;}
.badge {display: inline-block; border-radius: 6px; padding: 1px 8px; font-size: .75rem; font-weight: 600;
        margin-left: 6px; vertical-align: middle;}
.b3 {background: #D8F3EE; color: #0B6169;} .b2 {background: #FBF0D2; color: #8A6410;}
.b1, .b0 {background: #EFEBE4; color: #7A7268;} .bd {background: #E8F0F7; color: #355C7D;}
.empty {background: #FFF8EC; border: 1px dashed #E9C46A; border-radius: 12px; padding: 12px 14px; color: #7A5B12;}
.stTabs [data-baseweb="tab"] {font-size: 1rem; font-weight: 600;}
div[data-testid="stMetric"] {background: white; border: 1px solid #E6DFD3; border-radius: 14px; padding: 12px 16px;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_pipeline(strategy: str) -> RagPipeline:
    return RagPipeline(strategy=strategy)


def source_card(hit, n=None, grade=None, dropped=False, text=True) -> str:
    m = hit.metadata
    cls = "src drop" if dropped else ("src g2" if grade == 2 else "src")
    badge = f'<span class="badge b{grade}">relevance {grade}/3</span>' if grade is not None else ""
    num = f"[{n}] " if n else ""
    body = html.escape(hit.text.split("\n", 1)[-1])
    excerpt = f'<div class="x">{body[:420]}{"…" if len(body) > 420 else ""}</div>' if text else ""
    return (f'<div class="{cls}"><span class="t">{num}{html.escape(m["title"])}</span>{badge}'
            f'<span class="badge bd">distance {hit.distance:.2f}</span>'
            f'<div class="m">📍 {html.escape(m["region"])} · {m["category"]} · best season: {m["best_season"] or "any"}'
            f'</div>{excerpt}</div>')


def render_sources(hits, grades, candidates, expanded=False, key=""):
    with st.expander(f"📚 Sources used ({len(hits)})", expanded=expanded):
        if not hits:
            st.markdown('<div class="empty">No relevant documents in the knowledge base — '
                        'the assistant answers honestly instead of guessing.</div>', unsafe_allow_html=True)
        for n, h in enumerate(hits, 1):
            st.markdown(source_card(h, n, grades.get(h.metadata["source_id"])), unsafe_allow_html=True)
        kept = {h.metadata["source_id"] for h in hits}
        dropped = [c for c in candidates if c.metadata["source_id"] not in kept]
        if dropped:
            st.caption(f"🧹 Filtered out by the re-ranker as irrelevant: {len(dropped)}")
            for c in dropped:
                st.markdown(source_card(c, grade=grades.get(c.metadata["source_id"], 0), dropped=True, text=False),
                            unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Retrieval")
    mode = st.radio("Mode", list(MODES), format_func=MODES.get,
                    index=list(MODES).index(settings.retrieval_strategy), label_visibility="collapsed")
    top_k = st.slider("Max documents in context (top-k)", 1, 8, settings.top_k)
    with st.expander("🎛️ Metadata filters"):
        region = st.selectbox("Region", ["Any"] + REGIONS)
        category = st.selectbox("Category", ["Any"] + CATEGORIES)
        season = st.selectbox("Season", ["Any"] + SEASONS)
    show_prompt = st.checkbox("Show the prompt sent to the LLM")
    st.divider()
    st.caption(f"🤖 LLM: `{settings.chat_model}`")
    st.caption(f"🧬 Embeddings: `{settings.embedding_model}`")
    st.caption(f"🗄️ ChromaDB @ {settings.chroma_host}:{settings.chroma_port}")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []

where = build_where(None if region == "Any" else region, None if category == "Any" else category,
                    None if season == "Any" else season)

try:
    pipeline = get_pipeline(mode)
    n_vectors = pipeline.store.count()
except Exception as exc:  # DB down or key missing
    st.error(f"Initialization failed: {exc}")
    st.stop()

st.markdown(
    f"""<div class="hero"><h1>🏔️ Steppe Guide</h1>
<p>Travel assistant for Kazakhstan that answers only from its curated knowledge base — now with
two-stage retrieval and LLM re-ranking.</p>
<div class="chips"><span class="chip">{MODES[mode]}</span><span class="chip">🗂️ {n_vectors} chunks · 31 places</span>
<span class="chip">🌐 EN · RU · KZ</span><span class="chip">📎 answers cite sources</span></div></div>""",
    unsafe_allow_html=True,
)

tab_chat, tab_compare, tab_eval = st.tabs(["💬 Chat", "⚖️ Baseline vs Advanced", "📊 Evaluation"])

# ---------------------------------------------------------------- chat
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []
        if st.query_params.get("q"):  # shareable links: ?q=your+question
            st.session_state.pending = st.query_params["q"]

    chat_area = st.container()  # messages go above the input box
    question = st.chat_input("Ask about places, food, seasons, visas… (English, русский, қазақша)")
    question = question or st.session_state.pop("pending", None)

    with chat_area:
        if not st.session_state.messages and not question:
            st.markdown("**Try one of these:**")
            cols = st.columns(len(EXAMPLES))
            for col, (icon, example) in zip(cols, EXAMPLES):
                if col.button(f"{icon} {example}", use_container_width=True):
                    st.session_state.pending = example
                    st.rerun()

    with chat_area:
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🏔️"):
                st.markdown(msg["content"])
                if msg.get("result"):
                    r = msg["result"]
                    st.caption(f"{MODES[r.strategy]} · {r.seconds:.1f}s")
                    render_sources(r.hits, r.grades, r.candidates, key=str(i))

        if question:
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
            with st.chat_message("user", avatar="🧑"):
                st.markdown(question)
            with st.chat_message("assistant", avatar="🏔️"):
                with st.spinner("Searching, re-ranking and writing the answer…" if mode == "llm_rerank"
                                else "Searching and writing the answer…"):
                    try:
                        result = pipeline.answer(question, history=history, top_k=top_k, where=where)
                    except Exception as exc:
                        st.error(f"Error: {exc}")
                        st.stop()
                st.markdown(result.answer)
                st.caption(f"{MODES[result.strategy]} · {result.seconds:.1f}s")
                render_sources(result.hits, result.grades, result.candidates, expanded=True)
                if show_prompt:
                    with st.expander("🧾 Prompt"):
                        st.json(result.prompt)
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": result.answer, "result": result},
            ]

# ---------------------------------------------------------------- side-by-side comparison
with tab_compare:
    st.markdown("Run the **same question** through both retrieval pipelines and see which documents "
                "each one puts into the LLM context.")
    picked = st.selectbox("Example", ["—"] + COMPARE_EXAMPLES, label_visibility="collapsed")
    cq = st.text_input("Question", value="" if picked == "—" else picked,
                       placeholder="Type a question or pick an example above")
    with_answers = st.checkbox("Also generate both answers with the LLM", value=False)
    if st.button("⚖️ Compare", type="primary") and cq:
        left, right = st.columns(2)
        for col, name in ((left, "baseline"), (right, "llm_rerank")):
            p = get_pipeline(name)
            with col:
                st.markdown("#### " + ("Baseline · Module 3" if name == "baseline" else "✨ Advanced · Module 4"))
                with st.spinner("Working…"):
                    if with_answers:
                        r = p.answer(cq, top_k=top_k, where=where)
                        hits, grades, cands = r.hits, r.grades, r.candidates
                    else:
                        hits = p.retrieve(cq, top_k=top_k, where=where)
                        grades = dict(getattr(p.retriever, "last_grades", {}))
                        cands = list(getattr(p.retriever, "last_candidates", []))
                st.metric("Documents in context", len(hits))
                if with_answers:
                    st.info(r.answer)
                if not hits:
                    st.markdown('<div class="empty">Empty context → honest “no information”.</div>',
                                unsafe_allow_html=True)
                for n, h in enumerate(hits, 1):
                    st.markdown(source_card(h, n, grades.get(h.metadata["source_id"]), text=False),
                                unsafe_allow_html=True)
                kept = {h.metadata["source_id"] for h in hits}
                for c in [c for c in cands if c.metadata["source_id"] not in kept]:
                    st.markdown(source_card(c, grade=grades.get(c.metadata["source_id"], 0), dropped=True,
                                            text=False), unsafe_allow_html=True)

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
        k = st.select_slider("Context size (top_k)", options=list(base["runs"]), value="4")
        b, a = base["runs"][k]["rows"], adv["runs"][k]["rows"]
        c1, c2, c3, c4 = st.columns(4)
        for col, label, key, scope in ((c1, "🎯 Context Precision", "precision", True),
                                       (c2, "🚫 Out-of-scope rejection", "rejected", False),
                                       (c3, "📥 Context Recall", "recall", True),
                                       (c4, "🧩 Complete context", "complete", True)):
            bv, av = mean_of(b, key, scope), mean_of(a, key, scope)
            col.metric(label, f"{av:.2f}", f"{(av / bv - 1) * 100:+.0f}% vs {bv:.2f}" if bv else "")
        st.caption("Test set: 58 in-scope questions (EN/RU/KZ; simple, paraphrased, multi-source) + "
                   "10 out-of-scope questions. Primary metrics: Context Precision and OOS rejection.")

        groups = [("lang", "en", "English"), ("lang", "ru", "Russian"), ("lang", "kk", "Kazakh"),
                  ("type", "simple", "Simple"), ("type", "paraphrase", "Paraphrased"), ("type", "multi", "Multi-source")]
        long = pd.DataFrame(
            [{"Condition": label, "System": sys_name, "Precision": mean_of([r for r in rows if r[f] == v], "precision")}
             for f, v, label in groups
             for sys_name, rows in (("Baseline (Module 3)", b), ("Advanced (Module 4)", a))])
        st.markdown("##### Context Precision by condition")
        chart = (
            alt.Chart(long)
            .mark_bar(cornerRadiusEnd=4, height=14)
            .encode(
                y=alt.Y("Condition:N", sort=[g[2] for g in groups], title=None),
                yOffset=alt.YOffset("System:N", sort=["Baseline (Module 3)", "Advanced (Module 4)"]),
                x=alt.X("Precision:Q", scale=alt.Scale(domain=[0, 1]), title="Context Precision"),
                color=alt.Color("System:N", sort=["Baseline (Module 3)", "Advanced (Module 4)"],
                                scale=alt.Scale(domain=["Baseline (Module 3)", "Advanced (Module 4)"],
                                                range=["#C9C2B6", "#0E7C86"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Condition", "System", alt.Tooltip("Precision:Q", format=".2f")],
            )
            .properties(height=340)
        )
        st.altair_chart(chart, use_container_width=True)

        trend = pd.DataFrame(
            {"Baseline precision": [mean_of(base["runs"][x]["rows"], "precision") for x in base["runs"]],
             "Advanced precision": [mean_of(adv["runs"][x]["rows"], "precision") for x in base["runs"]],
             "Baseline recall": [mean_of(base["runs"][x]["rows"], "recall") for x in base["runs"]],
             "Advanced recall": [mean_of(adv["runs"][x]["rows"], "recall") for x in base["runs"]]},
            index=[f"top_k={x}" for x in base["runs"]])
        st.markdown("##### Precision and recall across context sizes")
        st.dataframe(trend.style.format("{:.3f}"), use_container_width=True)

        extra_l, extra_r = st.columns(2)
        for col, name in ((extra_l, "stability"), (extra_r, "answers")):
            f = RESULTS / f"{name}.md"
            if f.exists():
                with col.expander("🔁 Run-to-run stability of the re-ranker" if name == "stability"
                                  else "🧪 End-to-end answer quality (LLM-as-judge)"):
                    st.markdown(f.read_text(encoding="utf-8").split("\n", 1)[1])

        report = PROJECT_ROOT / "REPORT.md"
        if report.exists():
            with st.expander("📄 Full report (REPORT.md)"):
                st.markdown(report.read_text(encoding="utf-8"))
