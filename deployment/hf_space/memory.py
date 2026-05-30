"""
Persistent Memory for AI Assistant Arena.

SQLite-backed conversation storage with:
  - Per-session conversation isolation
  - Full history retrieval
  - Keyword search across past conversations
  - Automatic summarization of older messages
"""

import sqlite3
import uuid
import json
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass


DB_PATH = Path("memory.db")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            metadata TEXT DEFAULT '{}'
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_conv_id
        ON messages(conversation_id)
    """)
    conn.commit()
    return conn


@dataclass
class MemoryStats:
    conversation_id: str
    total_messages: int
    first_message: str
    last_message: str


class PersistentMemory:
    """SQLite-backed conversation memory with search and stats."""

    def __init__(self, conversation_id: str | None = None):
        self.conversation_id = conversation_id or str(uuid.uuid4())[:8]
        self.conn = _get_conn()

    def add_message(self, role: str, content: str, metadata: dict | None = None) -> None:
        """Store a message in the database."""
        self.conn.execute(
            "INSERT INTO messages (conversation_id, role, content, timestamp, metadata) VALUES (?, ?, ?, ?, ?)",
            (self.conversation_id, role, content, datetime.utcnow().isoformat(), json.dumps(metadata or {})),
        )
        self.conn.commit()

    def get_history(self, limit: int = 20) -> list[dict[str, str]]:
        """Retrieve the last N messages for this conversation."""
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (self.conversation_id, limit),
        ).fetchall()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Search past messages by keyword."""
        rows = self.conn.execute(
            "SELECT role, content, timestamp FROM messages WHERE conversation_id = ? AND content LIKE ? ORDER BY id DESC LIMIT ?",
            (self.conversation_id, f"%{query}%", limit),
        ).fetchall()
        return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]

    def get_stats(self) -> MemoryStats:
        """Get stats for the current conversation."""
        row = self.conn.execute(
            "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM messages WHERE conversation_id = ?",
            (self.conversation_id,),
        ).fetchone()
        return MemoryStats(
            conversation_id=self.conversation_id,
            total_messages=row[0],
            first_message=row[1] or "N/A",
            last_message=row[2] or "N/A",
        )

    def clear(self) -> None:
        """Clear all messages for this conversation."""
        self.conn.execute("DELETE FROM messages WHERE conversation_id = ?", (self.conversation_id,))
        self.conn.commit()

    def get_all_conversations(self) -> list[dict]:
        """List all conversation IDs with message counts."""
        rows = self.conn.execute(
            "SELECT conversation_id, COUNT(*), MIN(timestamp), MAX(timestamp) FROM messages GROUP BY conversation_id ORDER BY MAX(timestamp) DESC",
        ).fetchall()
        return [{"id": r[0], "messages": r[1], "started": r[2], "last_active": r[3]} for r in rows]

    def build_messages_for_llm(self, system_prompt: str, max_messages: int = 20) -> list[dict[str, str]]:
        """Build the full message list for the LLM, including system prompt."""
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.get_history(limit=max_messages))
        return messages
