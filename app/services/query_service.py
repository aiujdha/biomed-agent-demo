from __future__ import annotations

import re
from typing import TYPE_CHECKING

from app.llm.client import LLMClient
from app.rag.embeddings import EmbeddingModel
from app.rag.hybrid import hybrid_retrieve, multi_query_hybrid_retrieve
from app.rag.prompts import DISCLAIMER, RAG_SYSTEM_PROMPT
from app.rag.vector_store import FaissVectorStore, SearchResult
from app.schemas.query import QueryResponse, SourceChunk

if TYPE_CHECKING:
    from app.query_rewrite.rewriter import QueryRewriter
    from app.rag.reranker import Reranker


STOP_WORDS = {
    "a",
    "an",
    "and",
    "is",
    "of",
    "the",
    "to",
    "what",
}


def _query_terms(question: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9]+", question.lower())
        if token not in STOP_WORDS and len(token) > 2
    }


def _keyword_overlap_score(result: SearchResult, terms: set[str]) -> int:
    if not terms:
        return 0
    chunk_terms = set(re.findall(r"[a-zA-Z0-9]+", result.chunk.text.lower()))
    return len(terms & chunk_terms)


def _compact_context(text: str) -> str:
    return " ".join(text.split())


def _excerpt(text: str, max_length: int = 240) -> str:
    return _compact_context(text)[:max_length]


class QueryService:
    def __init__(
        self,
        vector_store: FaissVectorStore,
        embedding_model: EmbeddingModel,
        llm_client: LLMClient,
        rag_mode: str = "dense",
        rrf_k: int = 60,
        reranker: Reranker | None = None,
        query_rewriter: "QueryRewriter | None" = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.llm_client = llm_client
        self.rag_mode = rag_mode
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.query_rewriter = query_rewriter

    def retrieve_sources(self, question: str, top_k: int) -> list[SourceChunk]:
        if self.rag_mode == "hybrid" and self.query_rewriter is not None:
            variants = self.query_rewriter.rewrite(question)
            results = multi_query_hybrid_retrieve(
                vector_store=self.vector_store,
                embedding_model=self.embedding_model,
                variants=variants,
                top_k=top_k,
                rrf_k=self.rrf_k,
                reranker=self.reranker,
            )
        else:
            query_vector = self.embedding_model.embed_query(question)
            if self.rag_mode == "hybrid":
                results = hybrid_retrieve(
                    vector_store=self.vector_store,
                    query_vector=query_vector,
                    query_text=question,
                    top_k=top_k,
                    rrf_k=self.rrf_k,
                    reranker=self.reranker,
                )
            else:
                fetch_k = max(top_k * 4, top_k)
                results = self.vector_store.search(query_vector=query_vector, top_k=fetch_k)
                terms = _query_terms(question)
                results = sorted(
                    results,
                    key=lambda result: (
                        _keyword_overlap_score(result, terms),
                        result.score,
                    ),
                    reverse=True,
                )[:top_k]
        sources = []
        for result in results:
            citation_id = f"{result.chunk.source}#{result.chunk.chunk_index}"
            sources.append(
                SourceChunk(
                    document_id=result.chunk.document_id,
                    source=result.chunk.source,
                    chunk_index=result.chunk.chunk_index,
                    score=result.score,
                    text=result.chunk.text,
                    citation_id=citation_id,
                    excerpt=_excerpt(result.chunk.text),
                    metadata={
                        "citation_id": citation_id,
                        "document_id": result.chunk.document_id,
                        "source": result.chunk.source,
                        "chunk_index": result.chunk.chunk_index,
                        "score": result.score,
                    },
                )
            )
        return sources

    def answer(self, question: str, top_k: int) -> QueryResponse:
        sources = self.retrieve_sources(question=question, top_k=top_k)
        context = "\n".join(
            f"[citation:{source.source}#{source.chunk_index}] {_compact_context(source.text)}"
            for source in sources
        )
        answer = self.llm_client.generate(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=f"Question: {question}\n\nContext:\n{context}",
        )
        return QueryResponse(answer=answer, sources=sources, disclaimer=DISCLAIMER)
