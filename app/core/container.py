from app.core.config import Settings, settings
from app.llm.client import FakeLLMClient, LLMClient, OpenAICompatibleClient
from app.rag.embeddings import (
    EmbeddingModel,
    HashEmbeddingModel,
    SentenceTransformerEmbedding,
)
from app.rag.reranker import BgeRerankerModel, NoopReranker, Reranker
from app.rag.vector_store import FaissVectorStore


def create_llm_client(cfg: Settings) -> LLMClient:
    if cfg.llm_provider == "openai-compatible":
        if not cfg.llm_api_key:
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER=openai-compatible"
            )
        return OpenAICompatibleClient(
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            model=cfg.llm_model,
        )
    return FakeLLMClient()


def create_embedding_model(cfg: Settings) -> EmbeddingModel:
    """Build the embedding model from settings.

    "hash" is the zero-dependency default. "sentence" loads a local
    sentence-transformers model and raises a clear error if the optional
    extras are not installed.
    """
    if cfg.embedding_provider == "sentence":
        return SentenceTransformerEmbedding(
            model_name=cfg.embedding_model_name,
            device=cfg.embedding_device,
            dimension=None,  # let the model report its own dimension
        )
    return HashEmbeddingModel(dimension=cfg.embedding_dimension)


def create_reranker(cfg: Settings) -> Reranker:
    """Build the reranker from settings.

    "none" is the zero-dependency default (no rerank). "bge" loads a BGE
    cross-encoder and raises a clear error if the optional [semantic] extras
    are not installed.
    """
    if cfg.reranker_provider == "bge":
        return BgeRerankerModel(
            model_name=cfg.reranker_model_name, device=cfg.embedding_device
        )
    return NoopReranker()


embedding_model = create_embedding_model(settings)
# The vector store dimension must match whatever embedding model is in use.
# For "sentence" we cannot know the true dimension without loading the model,
# so we rely on the configured dimension (callers using sentence must align it).
vector_store = FaissVectorStore(dimension=settings.embedding_dimension)
llm_client = create_llm_client(settings)
reranker = create_reranker(settings)
