"""Tests for the pluggable reranker and its integration into retrieval."""

import pytest

from app.core.config import Settings
from app.core.container import create_reranker
from app.ingestion.chunking import DocumentChunk
from app.rag.reranker import BgeRerankerModel, NoopReranker, Reranker
from app.rag.vector_store import SearchResult


def _result(document_id: str, score: float, idx: int = 0) -> SearchResult:
    return SearchResult(
        chunk=DocumentChunk(
            document_id=document_id,
            source=f"{document_id}.md",
            chunk_index=idx,
            text=f"{document_id} content",
        ),
        score=score,
    )


class TestNoopReranker:
    def test_preserves_input_order(self) -> None:
        r = NoopReranker()
        items = [_result("a", 0.9), _result("b", 0.5), _result("c", 0.3)]
        out = r.rerank(query="q", results=items, top_k=3)
        assert [o.chunk.document_id for o in out] == ["a", "b", "c"]

    def test_respects_top_k(self) -> None:
        r = NoopReranker()
        items = [_result("a", 0.9), _result("b", 0.5), _result("c", 0.3)]
        out = r.rerank(query="q", results=items, top_k=2)
        assert len(out) == 2
        assert [o.chunk.document_id for o in out] == ["a", "b"]

    def test_empty_input(self) -> None:
        assert NoopReranker().rerank(query="q", results=[], top_k=3) == []


class TestRerankerFactory:
    def test_none_is_default(self) -> None:
        cfg = Settings(_env_file=None)
        r = create_reranker(cfg)
        assert isinstance(r, NoopReranker)

    def test_explicit_none(self) -> None:
        cfg = Settings(reranker_provider="none", _env_file=None)
        assert isinstance(create_reranker(cfg), NoopReranker)

    def test_bge_without_extras_raises(self) -> None:
        # When sentence-transformers is not installed, constructing the bge
        # reranker must raise a clear RuntimeError rather than a raw ImportError.
        cfg = Settings(reranker_provider="bge", _env_file=None)
        import builtins

        real_import = builtins.__import__

        def _block(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("simulated missing dependency")
            return real_import(name, *args, **kwargs)

        with pytest.MonkeyPatch().context() as mp:
            mp.setattr(builtins, "__import__", _block)
            with pytest.raises(RuntimeError, match=r"\[semantic\] extras"):
                create_reranker(cfg)


class TestRerankerProtocol:
    def test_noop_satisfies_protocol(self) -> None:
        r: Reranker = NoopReranker()
        assert hasattr(r, "rerank")
