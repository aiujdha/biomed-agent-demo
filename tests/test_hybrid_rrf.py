"""Tests for RRF fusion and hybrid retrieval mode."""

import pytest

from app.ingestion.chunking import DocumentChunk
from app.rag.hybrid import hybrid_retrieve, rrf_fusion
from app.rag.vector_store import FaissVectorStore, SearchResult


def _chunk(document_id: str, idx: int = 0, text: str | None = None) -> DocumentChunk:
    return DocumentChunk(
        document_id=document_id,
        source=f"{document_id}.md",
        chunk_index=idx,
        text=text or f"{document_id} content",
    )


def _result(document_id: str, score: float, idx: int = 0) -> SearchResult:
    return SearchResult(chunk=_chunk(document_id, idx), score=score)


class TestRRFFusion:
    def test_chunk_in_both_lists_scores_higher_than_one(self) -> None:
        dense = [_result("a", 0.9), _result("b", 0.5)]
        sparse = [_result("a", 3.1), _result("c", 2.0)]
        fused = rrf_fusion(dense, sparse, k=60)
        # 'a' is rank 1 in both -> 1/61 + 1/61
        a = next(r for r in fused if r.chunk.document_id == "a")
        assert a.score == pytest.approx(2 * (1 / 61), abs=1e-6)
        # 'a' must beat 'b' (only in dense, rank 2) and 'c' (only in sparse, rank 2)
        assert fused[0].chunk.document_id == "a"

    def test_chunk_only_in_one_list_still_appears(self) -> None:
        dense = [_result("a", 0.9)]
        sparse = [_result("b", 3.1)]
        fused = rrf_fusion(dense, sparse, k=60)
        ids = {r.chunk.document_id for r in fused}
        assert ids == {"a", "b"}

    def test_higher_rank_contributes_more(self) -> None:
        # rank 1 contributes 1/61, rank 2 contributes 1/62
        dense = [_result("a", 0.9), _result("b", 0.8)]
        sparse: list[SearchResult] = []
        fused = rrf_fusion(dense, sparse, k=60)
        a = next(r for r in fused if r.chunk.document_id == "a")
        b = next(r for r in fused if r.chunk.document_id == "b")
        assert a.score > b.score

    def test_k_parameter_changes_weighting(self) -> None:
        dense = [_result("a", 0.9)]
        sparse: list[SearchResult] = []
        small_k = rrf_fusion(dense, sparse, k=1)
        big_k = rrf_fusion(dense, sparse, k=1000)
        # 1/(1+1) > 1/(1000+1)
        assert small_k[0].score > big_k[0].score

    def test_empty_inputs_yield_empty(self) -> None:
        assert rrf_fusion([], []) == []

    def test_deterministic_on_ties(self) -> None:
        # Two chunks each present only in dense at the same contribution: tie
        # broken by dense rank, so order is stable across calls.
        dense = [_result("a", 0.5), _result("b", 0.5)]
        sparse: list[SearchResult] = []
        first = [r.chunk.document_id for r in rrf_fusion(dense, sparse)]
        second = [r.chunk.document_id for r in rrf_fusion(dense, sparse)]
        assert first == second

    def test_prefers_dense_payload_on_overlap(self) -> None:
        # Same chunk appears in both; the fused result carries the dense score
        # field (we keep dense's chunk object).
        dense = [_result("a", 0.42)]
        sparse = [SearchResult(chunk=_chunk("a", text="sparse text"), score=9.9)]
        fused = rrf_fusion(dense, sparse)
        a = next(r for r in fused if r.chunk.document_id == "a")
        assert a.chunk.text == "a content"


class TestHybridRetrieve:
    def _store_with_corpus(self) -> FaissVectorStore:
        import math

        store = FaissVectorStore(dimension=16)
        chunks = [
            _chunk("sop", text="cell culture thawing passaging cryopreservation"),
            _chunk("review", text="antibody drug conjugate oncology ADC review"),
            _chunk("trial", text="phase II ADC trial objective response rate endpoint"),
            _chunk("criteria", text="inclusion HER2 positive solid tumors ECOG"),
        ]
        vectors = []
        for i, _ in enumerate(chunks):
            v = [0.0] * store.dimension
            v[i] = 1.0
            norm = math.sqrt(sum(x * x for x in v))
            vectors.append([x / norm for x in v])
        store.add(chunks, vectors)
        return store

    def test_returns_at_most_top_k(self) -> None:
        store = self._store_with_corpus()
        # arbitrary query vector; text drives the sparse side
        results = hybrid_retrieve(
            store, query_vector=[1.0] * 16, query_text="ADC trial endpoint", top_k=2
        )
        assert len(results) <= 2

    def test_fusion_combines_dense_and_sparse(self) -> None:
        store = self._store_with_corpus()
        results = hybrid_retrieve(
            store, query_vector=[1.0] * 16, query_text="ADC trial endpoint", top_k=4
        )
        ids = {r.chunk.document_id for r in results}
        # The query terms strongly match 'trial'; it must be present.
        assert "trial" in ids
        assert all(isinstance(r.score, float) for r in results)

    def test_top_k_zero_returns_empty(self) -> None:
        store = self._store_with_corpus()
        assert hybrid_retrieve(store, query_vector=[1.0] * 16, query_text="ADC", top_k=0) == []
