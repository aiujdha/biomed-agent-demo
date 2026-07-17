import pytest

from app.core.config import Settings
from app.core.container import create_embedding_model
from app.rag.embeddings import (
    EmbeddingModel,
    HashEmbeddingModel,
    SentenceTransformerEmbedding,
)


class TestHashEmbedding:
    def test_is_deterministic(self) -> None:
        model = HashEmbeddingModel(dimension=384)
        a = model.embed_query("antibody drug conjugate")
        b = model.embed_query("antibody drug conjugate")
        assert a == b, "identical text must produce identical vectors"

    def test_dimension_matches_config(self) -> None:
        model = HashEmbeddingModel(dimension=256)
        vec = model.embed_query("clinical trial")
        assert len(vec) == 256, "vector length must equal the configured dimension"

    def test_is_l2_normalized(self) -> None:
        import math

        model = HashEmbeddingModel(dimension=384)
        vec = model.embed_query("HER2 positive solid tumors phase II")
        norm = math.sqrt(sum(v * v for v in vec))
        assert abs(norm - 1.0) < 1e-6, "non-empty text must yield a unit vector"

    def test_empty_text_yields_zero_vector(self) -> None:
        model = HashEmbeddingModel(dimension=384)
        vec = model.embed_query("")
        assert all(v == 0.0 for v in vec), "no tokens must yield the zero vector"

    def test_embed_documents_maps_over_texts(self) -> None:
        model = HashEmbeddingModel(dimension=384)
        vecs = model.embed_documents(["alpha", "beta"])
        assert len(vecs) == 2
        assert vecs[0] == model.embed_query("alpha")


class TestEmbeddingFactory:
    def test_hash_is_returned_by_default(self) -> None:
        cfg = Settings(_env_file=None)
        model = create_embedding_model(cfg)
        assert isinstance(model, HashEmbeddingModel)

    def test_hash_respects_configured_dimension(self) -> None:
        cfg = Settings(embedding_dimension=512, _env_file=None)
        model = create_embedding_model(cfg)
        assert isinstance(model, HashEmbeddingModel)
        assert model.dimension == 512

    def test_sentence_provider_without_extras_raises(self) -> None:
        # When sentence-transformers is not installed, constructing the sentence
        # provider must raise a clear, actionable RuntimeError rather than a raw
        # ImportError. We force the import to fail via monkeypatch.
        cfg = Settings(embedding_provider="sentence", _env_file=None)
        import builtins

        real_import = builtins.__import__

        def _block_sentence_transformers(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("simulated missing dependency")
            return real_import(name, *args, **kwargs)

        with pytest.MonkeyPatch().context() as mp:
            mp.setattr(builtins, "__import__", _block_sentence_transformers)
            with pytest.raises(RuntimeError, match=r"\[semantic\] extras"):
                create_embedding_model(cfg)


class TestEmbeddingProtocol:
    def test_hash_satisfies_protocol(self) -> None:
        # Structural typing: HashEmbeddingModel has embed_documents + embed_query,
        # so it satisfies the EmbeddingModel Protocol without inheriting it.
        model: EmbeddingModel = HashEmbeddingModel()
        assert hasattr(model, "embed_documents")
        assert hasattr(model, "embed_query")
