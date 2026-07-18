"""Tests for the layered memory system."""

from pathlib import Path

import pytest

from app.memory import MemoryManager, MemoryStore
from app.rag.embeddings import HashEmbeddingModel


@pytest.fixture
def manager(tmp_path: Path) -> MemoryManager:
    store = MemoryStore(db_path=tmp_path / "mem.db")
    return MemoryManager(
        store=store,
        embedding_model=HashEmbeddingModel(dimension=64),
        working_limit=4,
        episodic_limit=3,
        semantic_limit=3,
    )


class TestWorkingMemory:
    def test_round_trip_one_turn(self, manager: MemoryManager) -> None:
        manager.consolidate(
            session_id="s1", turn=1, question="What is ADC?", answer="ADC is a drug conjugate."
        )
        snap = manager.recall(question="ADC", session_id="s1")
        assert len(snap.working) == 2  # query + answer
        roles = {w.role for w in snap.working}
        assert roles == {"query", "answer"}

    def test_fifo_trim(self, manager: MemoryManager) -> None:
        # working_limit=4 -> after 3 turns (6 rows) only the 4 most recent survive
        for t in range(1, 4):
            manager.consolidate(
                session_id="s1",
                turn=t,
                question=f"question {t}",
                answer=f"answer {t}",
            )
        snap = manager.recall(question="x", session_id="s1")
        assert len(snap.working) <= 4
        # the oldest turn's query should be evicted
        contents = [w.content for w in snap.working]
        assert not any("question 1" in c for c in contents)


class TestEpisodicMemory:
    def test_recall_orders_by_overlap_and_recency(
        self, manager: MemoryManager
    ) -> None:
        manager.consolidate("s1", 1, "cell culture protocol", "thaw cells at 37C.")
        manager.consolidate("s1", 2, "ADC trial endpoint", "primary endpoint is ORR.")
        manager.consolidate("s1", 3, "inclusion criteria", "HER2 positive patients.")
        snap = manager.recall(question="ADC trial", session_id="s1")
        # the ADC-related episodic event should rank first
        assert "ADC" in snap.episodic[0].summary or "ADC" in snap.episodic[0].event_type
        assert len(snap.episodic) <= 3


class TestSemanticMemory:
    def test_facts_extracted_and_recalled(self, manager: MemoryManager) -> None:
        manager.consolidate(
            session_id="s1",
            turn=1,
            question="What is the ADC trial?",
            answer="ADC-101 is an antibody drug conjugate for HER2 tumors.",
        )
        snap = manager.recall(question="ADC antibody conjugate", session_id="s1")
        assert len(snap.semantic) > 0
        # recalled statement should mention the answer content
        assert any("ADC" in s.statement or "conjugate" in s.statement for s in snap.semantic)

    def test_recall_empty_when_nothing_stored(self, manager: MemoryManager) -> None:
        snap = manager.recall(question="anything", session_id="never")
        assert snap.working == []
        assert snap.episodic == []
        assert snap.semantic == []


class TestSessionIsolation:
    def test_sessions_do_not_leak(self, manager: MemoryManager) -> None:
        manager.consolidate("s1", 1, "question A", "answer A")
        manager.consolidate("s2", 1, "question B", "answer B")
        snap_s1 = manager.recall(question="A", session_id="s1")
        snap_s2 = manager.recall(question="B", session_id="s2")
        s1_text = " ".join(w.content for w in snap_s1.working)
        s2_text = " ".join(w.content for w in snap_s2.working)
        assert "question A" in s1_text and "question B" not in s1_text
        assert "question B" in s2_text and "question A" not in s2_text
