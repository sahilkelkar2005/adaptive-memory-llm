import sqlite3
import json
from datetime import datetime
import config

def get_connection():
    """Create and return a database connection."""
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    return conn


def initialize_database():
    """Create all tables if they don't already exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Table 1: raw conversation messages
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT    NOT NULL,
            role        TEXT    NOT NULL,  -- 'user' or 'assistant'
            content     TEXT    NOT NULL,
            timestamp   TEXT    NOT NULL
        )
    """)

    # Table 2: extracted memories
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id       TEXT    NOT NULL,
            memory_text      TEXT    NOT NULL,
            category         TEXT    NOT NULL,
            importance_score REAL    NOT NULL,
            access_count     INTEGER DEFAULT 0,
            last_accessed    TEXT,
            timestamp        TEXT    NOT NULL
        )
    """)


    # Table 3: conversation summaries
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS summaries (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            summary     TEXT NOT NULL,
            message_range TEXT NOT NULL,  -- e.g. "1-50"
            timestamp   TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()
    print("Database initialized successfully.")


# ── Message functions ─────────────────────────────────────────

def save_message(session_id, role, content):
    """Save a single message to the database."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO messages (session_id, role, content, timestamp)
        VALUES (?, ?, ?, ?)
    """, (session_id, role, content, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def get_recent_messages(session_id, limit=None):
    """Get the most recent N messages for a session."""
    if limit is None:
        limit = config.MAX_RECENT_MESSAGES

    conn = get_connection()
    rows = conn.execute("""
        SELECT role, content, timestamp
        FROM messages
        WHERE session_id = ?
        ORDER BY id DESC
        LIMIT ?
    """, (session_id, limit)).fetchall()
    conn.close()

    # Reverse so oldest is first
    return list(reversed([dict(r) for r in rows]))


def get_message_count(session_id):
    """Return total number of messages in a session."""
    conn = get_connection()
    count = conn.execute("""
        SELECT COUNT(*) FROM messages WHERE session_id = ?
    """, (session_id,)).fetchone()[0]
    conn.close()
    return count


# ── Memory functions ──────────────────────────────────────────

def save_memory(session_id, memory_text, category, importance_score):
    """Save an extracted memory to the database."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO memories
            (session_id, memory_text, category, importance_score, timestamp)
        VALUES (?, ?, ?, ?, ?)
    """, (session_id, memory_text, category, importance_score,
          datetime.now().isoformat()))
    conn.commit()
    conn.close()


def get_all_memories(session_id):
    """Get all memories for a session."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM memories
        WHERE session_id = ?
        ORDER BY importance_score DESC
    """, (session_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_memory_access(memory_id):
    """Increment access count and update last accessed time."""
    conn = get_connection()
    conn.execute("""
        UPDATE memories
        SET access_count = access_count + 1,
            last_accessed = ?
        WHERE id = ?
    """, (datetime.now().isoformat(), memory_id))
    conn.commit()
    conn.close()


def delete_memory(memory_id):
    """Delete a memory by ID (used by decay system)."""
    conn = get_connection()
    conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    conn.commit()
    conn.close()


# ── Summary functions ─────────────────────────────────────────

def save_summary(session_id, summary_text, message_range):
    """Save a conversation summary."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO summaries (session_id, summary, message_range, timestamp)
        VALUES (?, ?, ?, ?)
    """, (session_id, summary_text, message_range,
          datetime.now().isoformat()))
    conn.commit()
    conn.close()


def get_latest_summary(session_id):
    """Get the most recent summary for a session."""
    conn = get_connection()
    row = conn.execute("""
        SELECT * FROM summaries
        WHERE session_id = ?
        ORDER BY id DESC
        LIMIT 1
    """, (session_id,)).fetchone()
    conn.close()
    return dict(row) if row else None