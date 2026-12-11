"""Retrieval strategies of the RAG subsystem. Every strategy: (question, top_k, where) -> List[SearchHit].

baseline    - the original Module 3 retrieval: one embedding of the raw question, top-k vector search,
              fixed cosine-distance cut-off.
llm_rerank  - Module 4 enhancement: two-stage retrieval. Stage 1 (recall): vector search over-fetches
              a wide candidate pool with a loose cut-off. Stage 2 (precision): an LLM reads the question
              and every candidate, grades its relevance 0-3, and only sources graded >= 2 are kept,
              ordered by grade. Out-of-scope questions end up with an empty context.
"""
import hashlib
import json
import re
import time
from typing import Callable, Dict, List, Optional

from .config import PROJECT_ROOT, settings
from .embeddings import EmbeddingsClient
from .vector_store import SearchHit, VectorStore

Strategy = Callable[..., List[SearchHit]]


class Baseline:
    """Original Module 3 retrieval: raw question -> one embedding -> top-k cosine search -> distance cut-off."""

    def __init__(self, embedder=None, store=None):
        self.embedder = embedder or EmbeddingsClient()
        self.store = store or VectorStore()

    def __call__(self, question: str, top_k: int = settings.top_k, where=None) -> List[SearchHit]:
        hits = self.store.search(self.embedder.embed_one(question), top_k=top_k, where=where)
        return [h for h in hits if h.distance <= settings.max_distance]


RERANK_PROMPT = """You are the relevance judge of a retrieval system for a Kazakhstan travel assistant.
For the USER QUESTION below, grade EVERY candidate document by how useful it is for writing the answer:
  3 = directly answers the question or a part of it (for multi-part questions each needed document gets 3)
  2 = contains facts that are clearly useful for the answer (logistics, season, how to get there for the asked trip)
  1 = same topic or region, but the answer would not use it
  0 = unrelated
The question may be in English, Russian or Kazakh; documents are in English - judge by meaning.
If the question is about something the documents do not cover (another country, unrelated topic),
grade all documents 0 or 1. Be strict: a document is NOT relevant just because it mentions the same city.

USER QUESTION: {question}

CANDIDATES:
{candidates}

Return ONLY a JSON object mapping candidate number to grade, e.g. {{"1": 3, "2": 0, "3": 2}}."""


class LLMRerank:
    """Two-stage retrieval: wide vector search (recall) + LLM relevance grading and filtering (precision)."""

    candidates: int = 8           # stage-1 pool size (chunks)
    candidate_distance: float = 0.55  # loose cut-off: let the judge decide, not the distance
    min_grade: int = 2

    def __init__(self, embedder=None, store=None, llm=None, use_cache: bool = True):
        self.embedder = embedder or EmbeddingsClient()
        self.store = store or VectorStore()
        self._llm = llm
        self.use_cache = use_cache
        self.cache_path = PROJECT_ROOT / ".cache" / "rerank.json"
        self._cache: Dict[str, Dict[str, int]] = (
            json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {})
        self.last_grades: Dict[str, int] = {}  # source_id -> grade of the last call (shown in the UI)
        self.last_candidates: List[SearchHit] = []

    @property
    def llm(self):
        if self._llm is None:
            from .llm import LLMClient
            self._llm = LLMClient()
        return self._llm

    def _grade(self, question: str, sources: List[SearchHit]) -> Dict[str, int]:
        blocks = []
        for n, h in enumerate(sources, 1):
            m = h.metadata
            blocks.append(f"[{n}] {m['title']} (region: {m['region']}, category: {m['category']})\n"
                          f"{h.text.split(chr(10), 1)[-1]}")
        prompt = RERANK_PROMPT.format(question=question, candidates="\n\n".join(blocks))
        key = hashlib.sha256(f"{self.llm.model}\n{prompt}".encode("utf-8")).hexdigest()
        if self.use_cache and key in self._cache:
            raw = self._cache[key]
        else:
            raw = self._ask_json(prompt)
            if self.use_cache:  # fresh (uncached) runs must not overwrite the reference cache
                self._cache[key] = raw
                self.cache_path.parent.mkdir(exist_ok=True)
                self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        return {sources[int(n) - 1].metadata["source_id"]: int(g)
                for n, g in raw.items() if str(n).isdigit() and 1 <= int(n) <= len(sources)}

    def _ask_json(self, prompt: str) -> Dict[str, int]:
        for attempt in range(5):
            try:
                text = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0)
                match = re.search(r"\{.*\}", text, re.S)
                return json.loads(match.group(0)) if match else {}
            except json.JSONDecodeError:
                return {}
            except Exception as exc:  # rate limits / transient API errors
                if attempt == 4:
                    raise
                wait = 15 * (attempt + 1)
                print(f"  LLM error ({type(exc).__name__}), retry in {wait}s")
                time.sleep(wait)
        return {}

    def __call__(self, question: str, top_k: int = settings.top_k, where=None) -> List[SearchHit]:
        hits = self.store.search(self.embedder.embed_one(question), top_k=self.candidates, where=where)
        hits = [h for h in hits if h.distance <= self.candidate_distance]
        # one candidate per source: keep the closest chunk of each document
        best: Dict[str, SearchHit] = {}
        for h in hits:
            sid = h.metadata["source_id"]
            if sid not in best or h.distance < best[sid].distance:
                best[sid] = h
        sources = sorted(best.values(), key=lambda h: h.distance)
        self.last_candidates = sources
        if not sources:
            self.last_grades = {}
            return []
        grades = self._grade(question, sources)
        self.last_grades = grades
        kept = [h for h in sources if grades.get(h.metadata["source_id"], 0) >= self.min_grade]
        kept.sort(key=lambda h: (-grades[h.metadata["source_id"]], h.distance))
        return kept[:top_k]


STRATEGIES: Dict[str, type] = {
    "baseline": Baseline,
    "llm_rerank": LLMRerank,
}


def make_strategy(name: str, **kwargs) -> Strategy:
    return STRATEGIES[name](**kwargs)
