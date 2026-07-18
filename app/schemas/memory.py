"""Pydantic models for the layered memory system."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


MemoryLayer = Literal["working", "episodic", "semantic"]


class WorkingMemoryItem(BaseModel):
    """A single turn within the current session (query or answer summary)."""

    session_id: str
    turn: int
    role: Literal["query", "answer"]
    content: str


class EpisodicMemoryItem(BaseModel):
    """A project-level event (e.g. a research run), recalled by recency +
    keyword overlap."""

    session_id: str
    event_type: str
    summary: str
    importance: float = 0.5


class SemanticMemoryFact(BaseModel):
    """A structured fact extracted from an answer, recalled by vector
    similarity over its statement."""

    fact_type: Literal["fact", "decision", "open_question", "preference"]
    subject: str
    predicate: str
    object: str
    statement: str  # pre-rendered "subject predicate object" for embedding


class MemorySnapshot(BaseModel):
    """A read-only view of recalled memory, returned by MemoryManager.recall."""

    working: list[WorkingMemoryItem] = []
    episodic: list[EpisodicMemoryItem] = []
    semantic: list[SemanticMemoryFact] = []
