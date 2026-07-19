"""Tests for query rewrite and multi-query retrieval fusion."""

import math
from unittest.mock import MagicMock

import pytest

from app.ingestion.chunking import DocumentChunk
from app.query_rewrite.rewriter import QueryRewriter, RewriteVariant
from app.rag.embeddings import HashEmbeddingModel
from app.rag.hybrid import multi_query_hybrid_retrieve
from app.rag.vector_store import FaissVectorStore


def _add_corpus(store: FaissVectorStore, docs: list[tuple[str, str]]) -> None:
    chunks = [
        DocumentChunk(document_id=did, source=f"{did}.md", chunk_index=0, text=text)
        for did, text in docs
    ]
    vectors = []
    for i, _ in enumerate(chunks):
        v = [0.0] * store.dimension
        v[i] = 1.0
        n = math.sqrt(sum(x * x for x in v))
        vectors.append([x / n for x in v])
    store.add(chunks, vectors)


class TestStandalone:
    def test_strips_leading_pronoun(self) -> None:
        rw = QueryRewriter()
        v = rw.rewrite("it is about ADC trials")
        standalone = next((x for x in v if x.strategy == "standalone"), None)
        assert standalone is not None
        assert standalone.query.lower().startswith("is about")

    def test_baseline_always_present(self) -> None:
        rw = QueryRewriter()
        v = rw.rewrite("ADC trial endpoint")
        assert v[0].strategy == "baseline"
        assert v[0].weight == 1.0

    def test_no_pronoun_no_standalone(self) -> None:
        # if standalone equals the baseline after stripping, it's deduped out
        rw = QueryRewriter()
        v = rw.rewrite("ADC trial")
        strategies = {x.strategy for x in v}
        assert "standalone" not in strategies


class TestLLMVariants:
    def test_fake_llm_skips_step_back_and_hyde(self) -> None:
        # under the fake LLM, only baseline (+ standalone) are produced
        from app.llm.client import FakeLLMClient

        rw = QueryRewriter(llm_client=FakeLLMClient())
        v = rw.rewrite("What is the ADC trial endpoint?")
        strategies = {x.strategy for x in v}
        assert "step_back" not in strategies
        assert "hyde" not in strategies

    def test_real_llm_produces_step_back_and_hyde(self) -> None:
        fake_openai = MagicMock()
        fake_openai.__class__.__name__ = "OpenAICompatibleClient"
        fake_openai.generate = MagicMock(
            side_effect=[
                "What are the typical endpoints of antibody drug conjugate trials?",
                "The ADC trial measures objective response rate as its primary endpoint.",
            ]
        )
        rw = QueryRewriter(llm_client=fake_openai)
        v = rw.rewrite("ADC trial endpoint")
        strategies = {x.strategy for x in v}
        assert "step_back" in strategies
        assert "hyde" in strategies

    def test_llm_failure_skips_variant_gracefully(self) -> None:
        fake_openai = MagicMock()
        fake_openai.__class__.__name__ = "OpenAICompatibleClient"
        fake_openai.generate = MagicMock(side_effect=RuntimeError("API down"))
        rw = QueryRewriter(llm_client=fake_openai)
        v = rw.rewrite("ADC trial")
        # only baseline survives; LLM variants silently dropped
        assert all(x.strategy == "baseline" for x in v)


class TestMultiQueryFusion:
    def test_fuses_variants_and_returns_top_k(self) -> None:
        store = FaissVectorStore(dimension=16)
        _add_corpus(
            store,
            [
                ("trial", "phase II ADC trial objective response rate endpoint"),
                ("sop", "cell culture thawing passaging"),
                ("review", "ADC oncology literature review"),
            ],
        )
        emb = HashEmbeddingModel(dimension=16)
        variants = [
            RewriteVariant(query="ADC trial endpoint", strategy="baseline", weight=1.0),
            RewriteVariant(query="antibody drug conjugate", strategy="hyde", weight=0.8),
        ]
        results = multi_query_hybrid_retrieve(
            store, emb, variants, top_k=2
        )
        assert len(results) <= 2
        assert len(results) > 0

    def test_empty_variants_returns_empty(self) -> None:
        store = FaissVectorStore(dimension=16)
        emb = HashEmbeddingModel(dimension=16)
        assert multi_query_hybrid_retrieve(store, emb, [], top_k=3) == []
