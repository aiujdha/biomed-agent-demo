"""Reranker: optional cross-encoder re-ranking stage on top of retrieval.

Same pluggable pattern as embeddings: a Protocol plus a no-op default so the
default install stays zero-dependency, and a BGE cross-encoder implementation
that loads lazily only when the optional [semantic] extras are installed.
"""

from __future__ import annotations

from typing import Protocol

from app.rag.vector_store import SearchResult


class Reranker(Protocol):
    """Re-rank (query, candidates) into a better-ordered list of results."""

    def rerank(
        self, query: str, results: list[SearchResult], top_k: int
    ) -> list[SearchResult]: ...


class NoopReranker:
    """Default reranker: preserves input order, scores unchanged.

    Keeps the retrieval pipeline branch-free when no reranker is configured.
    """

    def rerank(
        self, query: str, results: list[SearchResult], top_k: int
    ) -> list[SearchResult]:
        return results[:top_k]


class BgeRerankerModel:
    """Cross-encoder reranker backed by BAAI/bge-reranker-base.

    Requires sentence-transformers/torch (the [semantic] extras). Imports are
    deferred so the default Noop path stays dependency-free.
    """

    def __init__(
        self, model_name: str = "BAAI/bge-reranker-base", device: str = "cpu"
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
            raise RuntimeError(
                "reranker_provider='bge' requires the optional [semantic] extras. "
                "Install with `uv sync --extra semantic`, or keep "
                "reranker_provider='none'."
            ) from exc
        self._model = CrossEncoder(model_name, device=device)

    def rerank(
        self, query: str, results: list[SearchResult], top_k: int
    ) -> list[SearchResult]:
        if not results:
            return []
        pairs = [(query, r.chunk.text) for r in results]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(scores, results), key=lambda pair: pair[0], reverse=True
        )
        return [
            SearchResult(chunk=r.chunk, score=round(float(s), 6))
            for s, r in ranked[:top_k]
        ]
