"""MemoryManager: single entry point to write and recall the three layers.

On each turn it writes:
- a working entry for the query and one for the answer
- an episodic event summarizing the turn
- one or more semantic facts extracted (heuristically) from the answer

Recall assembles a MemorySnapshot from all three layers.
"""

from __future__ import annotations

import re

from app.rag.embeddings import EmbeddingModel
from app.schemas.memory import (
    EpisodicMemoryItem,
    MemorySnapshot,
    SemanticMemoryFact,
    WorkingMemoryItem,
)
from app.memory.store import MemoryStore


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_PREFERENCE_HINTS = ("优先", "尽量", "不要", "prefer", "should", "must not")


def _tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2}


def _cosine(a: list[float], b: list[float]) -> float:
    # embeddings from HashEmbeddingModel are already L2-normalized, so dot == cos
    return sum(x * y for x, y in zip(a, b, strict=False))


class MemoryManager:
    def __init__(
        self,
        store: MemoryStore,
        embedding_model: EmbeddingModel,
        working_limit: int = 8,
        episodic_limit: int = 4,
        semantic_limit: int = 6,
    ) -> None:
        self.store = store
        self.embedding_model = embedding_model
        self.working_limit = working_limit
        self.episodic_limit = episodic_limit
        self.semantic_limit = semantic_limit

    # ---- write ----
    def consolidate(
        self,
        session_id: str,
        turn: int,
        question: str,
        answer: str,
        importance: float = 0.5,
    ) -> None:
        """Write a single QA turn into all three layers."""
        # working
        self.store.add_working(session_id, turn, "query", question)
        self.store.add_working(session_id, turn, "answer", _first_sentence(answer))
        self.store.trim_working(session_id, self.working_limit)

        # episodic
        summary = f"Q{turn}: {question.strip()[:120]}"
        self.store.add_episodic(
            session_id, event_type="qa_turn", summary=summary, importance=importance
        )

        # semantic: extract a couple of simple facts from the answer
        for fact in _extract_facts(answer):
            stmt = f"{fact.subject} {fact.predicate} {fact.object}"
            emb = self.embedding_model.embed_query(stmt)
            self.store.add_semantic(
                session_id=session_id,
                fact_type=fact.fact_type,
                subject=fact.subject,
                predicate=fact.predicate,
                object_=fact.object,
                statement=stmt,
                embedding=emb,
            )

    # ---- recall ----
    def recall(self, question: str, session_id: str) -> MemorySnapshot:
        working_rows = self.store.recent_working(session_id, self.working_limit)
        working = [WorkingMemoryItem(**r) for r in working_rows]

        episodic_rows = self._recall_episodic(question, session_id)
        episodic = [EpisodicMemoryItem(**r) for r in episodic_rows]

        semantic_rows = self._recall_semantic(question, session_id)
        semantic = [SemanticMemoryFact(**{k: v for k, v in r.items() if k != "embedding"}) for r in semantic_rows]

        return MemorySnapshot(working=working, episodic=episodic, semantic=semantic)

    def _recall_episodic(
        self, question: str, session_id: str
    ) -> list[dict]:
        rows = self.store.episodic_for_session(session_id, self.episodic_limit * 4)
        terms = _tokenize(question)
        scored: list[tuple[float, int, dict]] = []
        for i, row in enumerate(rows):
            overlap = len(terms & _tokenize(row["summary"]))
            # recency weight: rows are ordered newest first; later index = older
            recency = 1.0 / (1.0 + i)
            score = overlap * 2.0 + recency + float(row.get("importance", 0.5))
            scored.append((score, i, row))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [r for _, _, r in scored[: self.episodic_limit]]

    def _recall_semantic(
        self, question: str, session_id: str
    ) -> list[dict]:
        rows = self.store.semantic_for_session(session_id, self.semantic_limit * 4)
        if not rows:
            return []
        dim = self.embedding_model.dimension
        query_vec = self.embedding_model.embed_query(question)
        scored: list[tuple[float, int, dict]] = []
        for i, row in enumerate(rows):
            emb = MemoryStore.decode_embedding(row.get("embedding"), dim)
            score = _cosine(query_vec, emb)
            scored.append((score, i, row))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [r for _, _, r in scored[: self.semantic_limit]]


# ---- helpers ----
def _first_sentence(text: str) -> str:
    text = text.strip()
    for sep in (". ", "。", "\n"):
        if sep in text:
            return text.split(sep, 1)[0][:200]
    return text[:200]


def _extract_facts(answer: str) -> list[SemanticMemoryFact]:
    """Very small heuristic fact extractor: turn the first sentence or two into a
    generic 'fact' triple, plus a 'preference' if a preference cue is present.

    This is deliberately simple — no LLM — so the layer works offline. A richer
    extractor (LLM-based) can drop in later without changing the schema.
    """
    facts: list[SemanticMemoryFact] = []
    sentences = [s.strip() for s in re.split(r"[.。\n]", answer) if len(s.strip()) > 15]
    for sent in sentences[:2]:
        # naive SPO: first token-ish word as subject, rest as object
        words = sent.split()
        if len(words) < 3:
            continue
        facts.append(
            SemanticMemoryFact(
                fact_type="fact",
                subject=words[0],
                predicate="is about",
                object=" ".join(words[1:5]),
                statement=sent,
            )
        )
    lowered = answer.lower()
    if any(hint in lowered for hint in _PREFERENCE_HINTS):
        facts.append(
            SemanticMemoryFact(
                fact_type="preference",
                subject="user",
                predicate="prefers",
                object="per answer cues",
                statement=answer[:200],
            )
        )
    return facts[:3]
