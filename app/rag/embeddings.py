from typing import Protocol
import hashlib
import math
import re


class EmbeddingModel(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashEmbeddingModel:
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % self.dimension
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


class SentenceTransformerEmbedding:
    """Local semantic embedding backed by sentence-transformers.

    The sentence-transformers/torch dependencies are NOT installed by default;
    install the optional extras (`uv sync --extra semantic`) and set
    `EMBEDDING_PROVIDER=sentence`. Imports are deferred so the default "hash"
    path stays zero-dependency.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        dimension: int | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
            raise RuntimeError(
                "embedding_provider='sentence' requires the optional [semantic] "
                "extras. Install with `uv sync --extra semantic`, or switch to "
                "embedding_provider='hash'."
            ) from exc
        self._model = SentenceTransformer(model_name, device=device)
        # Prefer the model's true output dimension when the caller does not pin one.
        self.dimension = dimension or self._model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embs = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        return [emb.tolist() for emb in embs]

    def embed_query(self, text: str) -> list[float]:
        emb = self._model.encode(
            text, normalize_embeddings=True, convert_to_numpy=True
        )
        return emb.tolist()