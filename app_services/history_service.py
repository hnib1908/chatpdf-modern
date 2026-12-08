"""SQLite persistence for multi-turn chat sessions and structured page citations."""
import json
import sqlite3
import uuid
from datetime import datetime

DB_FILE = "chat_history.db"


def _connect(db_file: str = DB_FILE) -> sqlite3.Connection:
    conn = sqlite3.connect(db_file)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT,
            collection_name TEXT,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            sources TEXT,
            source_filenames TEXT,
            created_at TEXT
        )
        """
    )
    return conn


def _serialize_sources(sources) -> list:
    out = []
    for item in sources or []:
        if hasattr(item, "to_dict"):
            out.append(item.to_dict())
        elif isinstance(item, dict):
            out.append(item)
        else:
            out.append({"text": str(item)})
    return out


def create_session(collection_name: str, title: str, db_file: str = DB_FILE) -> str:
    """Create a new conversation session and return its UUID."""
    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    with _connect(db_file) as conn:
        conn.execute(
            "INSERT INTO sessions (id, title, collection_name, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, (title or "")[:80], collection_name, now, now),
        )
        conn.commit()
    return session_id


def add_message(
    session_id: str,
    role: str,
    content: str,
    sources=None,
    source_filenames=None,
    db_file: str = DB_FILE,
) -> None:
    """Append one message to a session and bump updated_at."""
    now = datetime.now().isoformat()
    serialized = _serialize_sources(sources)
    with _connect(db_file) as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, sources, source_filenames, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                session_id,
                role,
                content,
                json.dumps(serialized, ensure_ascii=False),
                json.dumps(source_filenames or [], ensure_ascii=False),
                now,
            ),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        conn.commit()


def list_sessions(db_file: str = DB_FILE) -> list[dict]:
    """Return all sessions ordered by most recently updated."""
    with _connect(db_file) as conn:
        rows = conn.execute(
            "SELECT id, title, collection_name, updated_at FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
    return [
        {"id": r[0], "title": r[1], "collection_name": r[2], "updated_at": r[3]}
        for r in rows
    ]


def load_messages(session_id: str, db_file: str = DB_FILE) -> list[dict]:
    """Load all messages of a session in chronological order (backward-compatible with legacy string citations)."""
    with _connect(db_file) as conn:
        rows = conn.execute(
            "SELECT role, content, sources, source_filenames FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()

    messages = []
    for role, content, sources_raw, filenames_raw in rows:
        parsed_sources = json.loads(sources_raw) if sources_raw else []
        parsed_filenames = json.loads(filenames_raw) if filenames_raw else []
        messages.append(
            {
                "role": role,
                "content": content,
                "sources": parsed_sources,
                "source_filenames": parsed_filenames,
            }
        )
    return messages


def delete_session(session_id: str, db_file: str = DB_FILE) -> None:
    with _connect(db_file) as conn:
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.commit()
