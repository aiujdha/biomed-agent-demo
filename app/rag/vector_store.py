import re

import faiss
import numpy as np
from pydantic import BaseModel

from app.ingestion.chunking import DocumentChunk

# Tokens are matched on runs of alphanumerics; CJK characters are split into
# single-character tokens so BM25 still produces sensible term frequencies for
# Chinese text without requiring a tokenizer dependency.
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> list[str]:
    """Lowercase + tokenize. Used by both indexing and querying so the two sides
    share an identical vocabulary (avoids the classic index/query tokenization
    mismatch that silently zeroes out BM25 scores)."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class SearchResult(BaseModel):
    chunk: DocumentChunk
    score: float


class FaissVectorStore:
    """In-memory dense (FAISS IndexFlatIP) + sparse (BM25) vector store.

    Dense vectors are expected to be L2-normalized so that inner product equals
    cosine similarity. The BM25 index is built lazily from the same `chunks` that
    back the dense index, and is rebuilt whenever the corpus changes via
    `add`/`clear`.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[DocumentChunk] = []
        self._bm25 = None  # BM25Okapi | None; built lazily, None = needs rebuild
        self._bm25_available = False  # False until a successful build

    @property
    def count(self) -> int:
        return len(self.chunks)

    def clear(self) -> None:
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = []
        self._bm25 = None
        self._bm25_available = False

    def add(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if not chunks:
            return
        matrix = np.array(vectors, dtype="float32")
        self.index.add(matrix)
        self.chunks.extend(chunks)
        # Corpus changed; the BM25 index is stale and must be rebuilt on next use.
        self._bm25 = None
        self._bm25_available = False

    def search(self, query_vector: list[float], top_k: int) -> list[SearchResult]:
        if self.index.ntotal == 0:
            return []
        query = np.array([query_vector], dtype="float32")
        scores, indexes = self.index.search(query, top_k)
        results: list[SearchResult] = []
        for score, index in zip(scores[0], indexes[0], strict=False):
            if index < 0:
                continue
            results.append(SearchResult(chunk=self.chunks[index], score=float(score)))
        return results

    def sparse_search(self, query: str, top_k: int) -> list[SearchResult]:
        """BM25 sparse retrieval over the indexed chunk corpus.

        Takes a raw query string (tokenized internally with the same `_tokenize`
        used at index time, guaranteeing vocabulary consistency) and returns the
        top_k chunks by BM25 score. Returns an empty list when the index is
        empty or rank-bm25 is not installed.
        """
        if not self.chunks:
            return []
        self._ensure_bm25()
        if not self._bm25_available:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        # Descending by score; drop zero-score (no term overlap) hits.
        ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
        results: list[SearchResult] = []
        for index, score in ranked:
            if score <= 0:
                continue
            results.append(SearchResult(chunk=self.chunks[index], score=float(score)))
            if len(results) >= top_k:
                break
        return results

    def _ensure_bm25(self) -> None:
        """Build the BM25 index from the current corpus if not yet built.

        rank-bm25 is an optional dependency; if it is not importable we mark the
        store as unavailable so `sparse_search` degrades to an empty result
        rather than raising.
        """
        if self._bm25_available or self._bm25 is not None:
            return
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            self._bm25_available = False
            self._bm25 = None
            return
        corpus_tokens = [_tokenize(chunk.text) for chunk in self.chunks]
        self._bm25 = BM25Okapi(corpus_tokens)
        self._bm25_available = True
