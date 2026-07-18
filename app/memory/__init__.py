"""Layered memory: working / episodic / semantic.

Three complementary stores with different lifetimes and recall strategies:
- working: the current session's turns, FIFO, short window
- episodic: project-level events, recalled by recency + keyword overlap
- semantic: structured facts, recalled by vector similarity over the statement
"""

from app.memory.manager import MemoryManager
from app.memory.store import MemoryStore

__all__ = ["MemoryManager", "MemoryStore"]
