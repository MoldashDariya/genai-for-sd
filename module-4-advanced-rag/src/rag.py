"""The RAG pipeline: user question -> retrieval strategy -> LLM with retrieved context."""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import settings
from .embeddings import EmbeddingsClient
from .llm import LLMClient
from .retrieval import STRATEGIES
from .vector_store import SearchHit, VectorStore

SYSTEM_PROMPT = """You are "Steppe Guide", a friendly travel assistant for Kazakhstan.
Answer ONLY using the facts from the CONTEXT section (retrieved from the travel knowledge base).
Rules:
- Cite the sources you used in square brackets with their number, e.g. [1], [2].
- If the context does not contain the answer, say honestly that the knowledge base has no
  information about it, and do not invent facts (prices, schedules, names).
- Give practical, structured answers (short paragraphs or bullet lists).
- Reply in the same language as the user's question (English, Russian or Kazakh)."""


@dataclass
class RagAnswer:
    question: str
    answer: str
    hits: List[SearchHit] = field(default_factory=list)
    prompt: List[Dict[str, str]] = field(default_factory=list)
    strategy: str = ""
    grades: Dict[str, int] = field(default_factory=dict)       # LLM relevance grade per source (rerank)
    candidates: List[SearchHit] = field(default_factory=list)  # stage-1 pool before reranking
    seconds: float = 0.0


def build_where(region: Optional[str] = None, category: Optional[str] = None,
                season: Optional[str] = None) -> Optional[Dict]:
    conditions = []
    if region:
        conditions.append({"region": region})
    if category:
        conditions.append({"category": category})
    if season:
        conditions.append({f"season_{season}": True})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def format_context(hits: List[SearchHit]) -> str:
    blocks = []
    for n, hit in enumerate(hits, 1):
        m = hit.metadata
        blocks.append(
            f"[{n}] {m['title']} (region: {m['region']}, category: {m['category']}, "
            f"best season: {m['best_season']}, duration: {m['duration']}, budget: {m['budget']})\n"
            f"{hit.text.split(chr(10), 1)[-1]}"
        )
    return "\n\n".join(blocks)


class RagPipeline:
    def __init__(self, embedder: Optional[EmbeddingsClient] = None, store: Optional[VectorStore] = None,
                 llm: Optional[LLMClient] = None, strategy: str = settings.retrieval_strategy):
        self.embedder = embedder or EmbeddingsClient()
        self.store = store or VectorStore()
        self._llm = llm
        self.strategy_name = strategy
        self.retriever = STRATEGIES[strategy](embedder=self.embedder, store=self.store)

    @property
    def llm(self) -> LLMClient:
        if self._llm is None:  # created lazily so retrieval works even without an LLM key
            self._llm = LLMClient()
        return self._llm

    def retrieve(self, question: str, top_k: int = settings.top_k, where: Optional[Dict] = None) -> List[SearchHit]:
        # baseline: embedding -> vector search -> distance cut-off
        # llm_rerank: wide vector search -> LLM relevance grading -> keep only relevant sources
        return self.retriever(question, top_k=top_k, where=where)

    def answer(self, question: str, history: Optional[List[Dict[str, str]]] = None,
               top_k: int = settings.top_k, where: Optional[Dict] = None,
               hits: Optional[List[SearchHit]] = None) -> RagAnswer:
        """`hits` lets a caller (the UI) run retrieval first to show progress, then reuse its result."""
        started = time.time()
        if hits is None:
            hits = self.retrieve(question, top_k=top_k, where=where)
        context = format_context(hits) if hits else "(no relevant documents found)"
        # 3. original user input + retrieved documents in ONE context window
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += (history or [])[-6:]
        messages.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"})
        text = self.llm.chat(messages)  # 4. LLM generates a grounded answer
        return RagAnswer(question=question, answer=text, hits=hits, prompt=messages, strategy=self.strategy_name,
                         grades=dict(getattr(self.retriever, "last_grades", {})),
                         candidates=list(getattr(self.retriever, "last_candidates", [])),
                         seconds=time.time() - started)
