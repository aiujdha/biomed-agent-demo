"""Hybrid retrieval: fuse dense (FAISS) and sparse (BM25) rankings via RRF.

Reciprocal Rank Fusion (RRF) is a rank-only fusion: it ignores the raw scores
from each retriever and combines positions instead, which works well when the
two retrievers produce scores on incompatible scales (cosine similarity vs BM25).

score(d) = sum over retrievers of 1 / (k + rank_in_that_retriever(d))
"""

from __future__ import annotations

from app.rag.vector_store import FaissVectorStore, SearchResult


def rrf_fusion(
    dense: list[SearchResult],
    sparse: list[SearchResult],
    k: int = 60,
) -> list[SearchResult]:
    """Fuse dense and sparse rankings with Reciprocal Rank Fusion.

    Ranks are 1-based within each list; chunks absent from a list contribute 0
    from that list. Ties are broken by (dense rank, sparse rank) so the result
    is deterministic. The returned score is the RRF sum (higher = better); the
    chunk payload is taken from the dense list when available, else sparse.
    """
    # rank starts at 1; position 0 is rank 1.
    dense_rank: dict[str, int] = {}
    for i, r in enumerate(dense):
        dense_rank[_key(r)] = i + 1
    sparse_rank: dict[str, int] = {}
    for i, r in enumerate(sparse):
        sparse_rank[_key(r)] = i + 1

    keys = set(dense_rank) | set(sparse_rank)
    fused: list[tuple[float, int, int, SearchResult]] = []
    for key in keys:
        dr = dense_rank.get(key, 0)
        sr = sparse_rank.get(key, 0)
        score = 0.0
        if dr:
            score += 1.0 / (k + dr)
        if sr:
            score += 1.0 / (k + sr)
        # prefer the dense payload (carries cosine score), fall back to sparse
        chunk = _lookup(dense, key) or _lookup(sparse, key)
        assert chunk is not None
        fused.append((score, dr, sr, chunk))

    # sort by rrf score desc, then dense rank asc, then sparse rank asc
    fused.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [SearchResult(chunk=t[3].chunk, score=round(t[0], 6)) for t in fused]


def _key(result: SearchResult) -> str:
    c = result.chunk
    return f"{c.document_id}#{c.chunk_index}"


def _lookup(results: list[SearchResult], key: str) -> SearchResult | None:
    for r in results:
        if _key(r) == key:
            return r
    return None


def hybrid_retrieve(
    vector_store: FaissVectorStore,
    query_vector: list[float],
    query_text: str,
    top_k: int,
    rrf_k: int = 60,
    candidate_multiplier: int = 4,
) -> list[SearchResult]:
    """Run dense + sparse retrieval and fuse via RRF, returning the top_k.

    Each retriever is over-fetched (top_k * candidate_multiplier) so RRF has
    enough overlap to fuse on; the final top_k is taken after fusion.
    """
    if top_k <= 0:
        return []
    fetch_k = max(top_k * candidate_multiplier, top_k)
    dense = vector_store.search(query_vector=query_vector, top_k=fetch_k)
    sparse = vector_store.sparse_search(query=query_text, top_k=fetch_k)
    fused = rrf_fusion(dense, sparse, k=rrf_k)
    return fused[:top_k]
