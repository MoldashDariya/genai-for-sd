"""Streamlit web UI for the Steppe Guide RAG assistant (Module 4: Advanced RAG).  Run:  streamlit run app.py"""
import html
import json
import time
from pathlib import Path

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
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div,
[data-testid="stMetricDelta"] div {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
.chip.warn {background: rgba(255,255,255,.32); border-color: white; font-weight: 600;}
.flow {display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; margin: 4px 0 2px 0;}
.step {flex: 1 1 150px; background: white; border: 1px solid #E6DFD3; border-radius: 12px; padding: 10px 12px;
       font-size: .86rem; color: #3A4650; line-height: 1.4;}
.step b {display: block; color: #0E7C86; font-size: .92rem; margin-bottom: 2px;}
.step.new {border: 1.5px solid #2A9D8F; background: #F2FBF9;}
.verdict {border-radius: 12px; padding: 10px 14px; margin: 6px 0 14px 0; background: #F2FBF9;
          border: 1px solid #BFE5DE; color: #0B4F55;}
.diag {background: white; border: 1px solid #F0C9C0; border-left: 5px solid #D1495B; border-radius: 12px;
       padding: 14px 18px; margin: 10px 0;}
.diag code {font-size: .85rem;}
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


def explain_error(exc: Exception) -> str:
    """Turn a raw exception into a short, actionable message for the user."""
    msg = str(exc)
    low = msg.lower()
    if "429" in msg or "quota" in low or "rate" in low or "resource_exhausted" in low:
        return "⏳ The LLM provider is rate-limiting requests. Wait ~30 seconds and ask again."
    if "401" in msg or "403" in msg or "api key" in low or "api_key" in low or "permission" in low:
        return "🔑 The API key was rejected. Check the API key (`OPENAI_API_KEY` / `DIAL_API_KEY`) in `.env` and restart the app."
    if "connect" in low or "timed out" in low or "timeout" in low or "name resolution" in low:
        return "🌐 Could not reach a service (ChromaDB or the LLM API). Check that ChromaDB is running and you are online."
    return f"⚠️ Something went wrong: {msg[:300]}"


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
except Exception as exc:  # DB down or key missing -> tell the user exactly how to fix it
    st.markdown(
        f"""<div class="diag"><b>🔌 The assistant can't start yet.</b><br>
{html.escape(explain_error(exc))}<br><br>
Most often ChromaDB is not running. Start it in a separate terminal, then reload this page:<br>
<code>./scripts/start_db.sh</code><br>
<span style="color:#6B7680;font-size:.85rem">Expected at {settings.chroma_host}:{settings.chroma_port}</span></div>""",
        unsafe_allow_html=True)
    if st.button("🔄 Retry"):
        st.cache_resource.clear()
        st.rerun()
    st.stop()

if n_vectors == 0:
    st.warning("The knowledge base is empty. Load the documents once with `python -m src.ingest --reset`, "
               "then reload the page.", icon="🗂️")
    st.stop()

active_filters = [v for v in (region, category, season) if v != "Any"]

filters_chip = (f'<span class="chip warn">🎛️ filter: {html.escape(" · ".join(active_filters))}</span>'
                if active_filters else "")
st.markdown(
    f"""<div class="hero"><h1>🏔️ Steppe Guide</h1>
<p>Travel assistant for Kazakhstan that answers only from its curated knowledge base — now with
two-stage retrieval and LLM re-ranking.</p>
<div class="chips"><span class="chip">{MODES[mode]}</span><span class="chip">🗂️ {n_vectors} chunks · 31 places</span>
<span class="chip">🌐 EN · RU · KZ</span><span class="chip">📎 answers cite sources</span>{filters_chip}</div></div>""",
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
    question = st.chat_input("Ask in English, русский or қазақша…", max_chars=1000)
    question = question or st.session_state.pop("pending", None)
    if question is not None and not question.strip():
        question = None

    with chat_area:
        if not st.session_state.messages and not question:
            with st.expander("🧭 How the Advanced mode works", expanded=False):
                st.markdown(
                    """<div class="flow">
<div class="step"><b>1 · Wide search</b>Vector search pulls up to 8 candidate places so nothing relevant is missed.</div>
<div class="step new"><b>2 · LLM re-ranking ✨</b>The LLM grades every candidate 0–3 for <i>this</i> question, in any language.</div>
<div class="step new"><b>3 · Keep only relevant</b>Grades below 2 are dropped; empty context → honest “no information”.</div>
<div class="step"><b>4 · Grounded answer</b>The LLM answers from the kept documents and cites them as [1], [2].</div>
</div>""", unsafe_allow_html=True)
                st.caption("Switch to Baseline in the sidebar to see the Module 3 behaviour, or open the "
                           "⚖️ tab to compare both on one question.")
            st.markdown("**Try one of these:**")
            for row in (EXAMPLES[:2], EXAMPLES[2:]):
                for col, (icon, example) in zip(st.columns(2), row):
                    if col.button(f"{icon} {example}", use_container_width=True):
                        st.session_state.pending = example
                        st.rerun()

    with chat_area:
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🏔️"):
                if msg.get("error"):
                    st.error(msg["content"])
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
            with st.chat_message("user", avatar="🧑"):
                st.markdown(question)
            with st.chat_message("assistant", avatar="🏔️"):
                started = time.time()
                result, error = None, None
                with st.status("Searching the knowledge base…", expanded=False) as status:
                    try:
                        st.write("🔎 Vector search" + (" (wide pool of candidates)" if mode == "llm_rerank" else ""))
                        hits = pipeline.retrieve(question, top_k=top_k, where=where)
                        if mode == "llm_rerank":
                            n_cand = len(getattr(pipeline.retriever, "last_candidates", []))
                            st.write(f"🧠 LLM re-ranking: kept **{len(hits)}** of {n_cand} candidates")
                        else:
                            st.write(f"📄 {len(hits)} documents passed the distance cut-off")
                        st.write("✍️ Writing the answer…")
                        result = pipeline.answer(question, history=history, top_k=top_k, where=where, hits=hits)
                        result.seconds = time.time() - started
                        status.update(label=f"Done in {result.seconds:.1f}s · " + (f"{len(hits)} source{'s' if len(hits) != 1 else ''}"
                                                                          if hits else "no relevant sources"),
                                      state="complete")
                    except Exception as exc:
                        error = explain_error(exc)
                        status.update(label="Failed", state="error")
                if error:
                    st.error(error)
                    st.session_state.messages += [{"role": "user", "content": question, "failed": True},
                                                  {"role": "assistant", "content": error, "error": True}]
                else:
                    if not result.hits and active_filters:
                        st.info("Nothing matched the active metadata filters — try clearing them in the sidebar.",
                                icon="🎛️")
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
    if st.button("⚖️ Compare", type="primary"):
        if not cq.strip():
            st.warning("Type a question or pick an example first.", icon="✍️")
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
                st.error(explain_error(exc))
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
                st.markdown(f'<div class="verdict">💡 {verdict}</div>', unsafe_allow_html=True)
                left, right = st.columns(2)
                for col, name in ((left, "baseline"), (right, "llm_rerank")):
                    hits, grades, cands, answer, secs = out[name]
                    with col:
                        st.markdown("#### " + ("Baseline" if name == "baseline" else "✨ Advanced"))
                        st.caption("Module 3 · vector search" if name == "baseline"
                                   else "Module 4 · LLM re-ranking")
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
                        kept = {h.metadata["source_id"] for h in hits}
                        dropped = [c for c in cands if c.metadata["source_id"] not in kept]
                        if dropped:
                            st.caption(f"🧹 Filtered out by the re-ranker: {len(dropped)}")
                        for c in dropped:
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
                f'<div class="verdict" style="{"" if ok else "background:#FFF8EC;border-color:#E9C46A;color:#7A5B12"}">'
                f'{"✅" if ok else "ℹ️"} <b>Acceptance criterion (≥ +30%)</b> · Context Precision at top_k={k}: '
                f'<b>{gain:+.1%}</b>, 95% CI of the gain <b>{lo:+.1%} … {hi:+.1%}</b> (paired bootstrap)'
                + (" — even the lower bound clears the threshold." if ok else
                   " — the lower bound is below 30% at this context size; top_k=4 is the operating point.")
                + ' Run-to-run fluctuation of the re-ranker (top_k=4, 3 runs): ±0.002.</div>', unsafe_allow_html=True)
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
