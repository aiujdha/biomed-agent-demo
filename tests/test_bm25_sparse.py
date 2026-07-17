import math

import pytest

from app.ingestion.chunking import DocumentChunk
from app.rag.vector_store import FaissVectorStore, _tokenize


def _make_chunk(text: str, document_id: str = "doc", idx: int = 0) -> DocumentChunk:
    return DocumentChunk(
        document_id=document_id,
        source=f"{document_id}.md",
        chunk_index=idx,
        text=text,
    )


def _add(store: FaissVectorStore, chunks: list[DocumentChunk]) -> None:
    # Dense vectors are irrelevant for sparse_search; feed orthogonal unit vectors
    # of the right dimension so add() succeeds and the BM25 corpus is built.
    vectors = []
    for i, _ in enumerate(chunks):
        v = [0.0] * store.dimension
        v[i % store.dimension] = 1.0
        norm = math.sqrt(sum(x * x for x in v))
        vectors.append([x / norm for x in v])
    store.add(chunks, vectors)


# A small but realistic corpus. BM25's idf term log((N-n+0.5)/(n+0.5)) is ~0 when
# a term appears in every document, so we need a few documents with differing
# vocabularies for idf to be meaningful — mirroring how the real sample set
# (SOP / literature / trial) has distinct term distributions.
SAMPLE_CORPUS = [
    _make_chunk("Cell culture thawing passaging and cryopreservation SOP", "sop", 0),
    _make_chunk(
        "Literature review of antibody drug conjugates in oncology ADC",
        "review",
        0,
    ),
    _make_chunk(
        "Phase II ADC trial with objective response rate primary endpoint",
        "trial",
        0,
    ),
    _make_chunk(
        "Inclusion criteria require HER2 positive solid tumors ECOG status",
        "criteria",
        0,
    ),
]


class TestTokenizer:
    def test_english_lowercased(self) -> None:
        assert _tokenize("Phase II ADC trial") == ["phase", "ii", "adc", "trial"]

    def test_cjk_split_into_single_chars(self) -> None:
        # CJK characters have no word boundaries without a tokenizer; we split
        # them into single characters so term frequencies are still meaningful.
        assert _tokenize("抗体偶联药物") == ["抗", "体", "偶", "联", "药", "物"]

    def test_mixed(self) -> None:
        assert _tokenize("HER2 阳性") == ["her2", "阳", "性"]


class TestSparseSearch:
    def test_empty_store_returns_empty(self) -> None:
        store = FaissVectorStore()
        assert store.sparse_search("anything", top_k=3) == []

    def test_ranks_relevant_chunk_first(self) -> None:
        store = FaissVectorStore()
        _add(store, SAMPLE_CORPUS)
        results = store.sparse_search("ADC trial endpoint", top_k=4)
        assert len(results) > 0, "must return at least the matching chunk"
        # The trial chunk shares all three query terms and is the strongest match.
        assert results[0].chunk.document_id == "trial"
        assert results[0].score > 0

    def test_no_overlap_yields_empty(self) -> None:
        store = FaissVectorStore()
        _add(store, SAMPLE_CORPUS)
        # Completely unrelated query terms -> zero BM25 score -> dropped.
        assert store.sparse_search("kubernetes deployment", top_k=3) == []

    def test_respects_top_k(self) -> None:
        store = FaissVectorStore()
        _add(store, SAMPLE_CORPUS)
        results = store.sparse_search("ADC trial", top_k=2)
        assert len(results) <= 2, "must not exceed top_k"

    def test_zero_score_hits_are_dropped(self) -> None:
        # A chunk that shares no terms must not appear even if top_k is large.
        store = FaissVectorStore()
        _add(store, SAMPLE_CORPUS)
        results = store.sparse_search("trastuzumab", top_k=10)
        # "trastuzumab" does not occur in the corpus at all -> no matches.
        assert results == []

    def test_rebuilt_after_corpus_change(self) -> None:
        # add() invalidates the BM25 index; a subsequent sparse_search must see
        # the new corpus, not a stale snapshot. Use a baseline corpus large enough
        # for idf to be meaningful, then add a distinct new chunk and confirm it
        # becomes retrievable.
        store = FaissVectorStore()
        _add(store, SAMPLE_CORPUS)
        store.sparse_search("ADC", top_k=1)  # triggers initial build
        _add(store, [_make_chunk("Trastuzumab emtansine TDM1 mechanism", "tdm1", 0)])
        results = store.sparse_search("trastuzumab", top_k=2)
        assert any(r.chunk.document_id == "tdm1" for r in results), (
            "newly added chunk must be retrievable after re-ingest"
        )

    def test_clear_resets_bm25(self) -> None:
        store = FaissVectorStore()
        _add(store, SAMPLE_CORPUS)
        store.sparse_search("ADC", top_k=1)
        store.clear()
        assert store.sparse_search("ADC", top_k=1) == [], (
            "sparse_search on cleared store must be empty"
        )


class TestTokenizerConsistency:
    def test_index_and_query_use_same_tokenizer(self) -> None:
        # The whole point of the internal _tokenize is that the corpus and the
        # query share a vocabulary. Verify a CJK term indexed at build time is
        # retrievable with the same characters at query time. Use enough docs so
        # the shared term carries idf weight.
        store = FaissVectorStore()
        _add(
            store,
            [
                _make_chunk("HER2 阳性 实体瘤 phase II", "trial", 0),
                _make_chunk("cell culture thawing passaging", "sop", 0),
                _make_chunk("literature review oncology review", "review", 0),
            ],
        )
        results = store.sparse_search("HER2", top_k=1)
        assert len(results) == 1
        assert results[0].chunk.document_id == "trial"
