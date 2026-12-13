"""Long-term memory (bonus): a LangGraph Store that survives restarts, so preferences like currency persist across runs."""
import os
import sqlite3

from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore


def get_store(path: str | None = None):
    try:
        conn = sqlite3.connect(path or os.getenv("MEMORY_DB", "scout_memory.db"), check_same_thread=False, isolation_level=None)
        store = SqliteStore(conn)
        store.setup()
        return store
    except Exception:          # read-only hosting disk: degrade to in-process memory instead of crashing
        return InMemoryStore()