from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "BioMed Knowledge API"
    app_version: str = "0.1.0"

    # --- LLM Provider ---
    llm_provider: Literal["fake", "openai-compatible"] = "fake"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # --- Embedding Provider ---
    # "hash" (default, zero-dep, runs offline/CI) or "sentence" (local semantic
    # model via sentence-transformers; requires the optional [semantic] extras).
    embedding_provider: Literal["hash", "sentence"] = "hash"
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_dimension: int = 384
    embedding_device: str = "cpu"

    # --- Retrieval ---
    # "dense" (default, FAISS only) or "hybrid" (dense + BM25 fused via RRF).
    rag_mode: Literal["dense", "hybrid"] = "dense"
    rrf_k: int = 60

    # --- Reranker ---
    # "none" (default, no rerank) or "bge" (BGE cross-encoder; needs [semantic]).
    reranker_provider: Literal["none", "bge"] = "none"
    reranker_model_name: str = "BAAI/bge-reranker-base"

    # --- Query Rewrite ---
    # When true and an LLM client is configured, multi-query retrieval runs
    # (standalone + step_back + HyDE variants fused by weight).
    query_rewrite_enabled: bool = False

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
