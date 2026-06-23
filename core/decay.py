import math
from datetime import datetime
import config
from db.sqlite_store import get_all_memories, delete_memory, get_connection
from db.vector_store import delete_memory_from_vector_store


def calculate_decay_score(importance, timestamp_str, access_count):
    """
    Calculate how relevant a memory still is today.

    Formula: score = importance × e^(-λ × days_old) × access_bonus

    Examples:
    - A 0.9 importance memory created today    → score ≈ 0.90
    - A 0.9 importance memory created 30 days ago → score ≈ 0.63
    - A 0.4 importance memory created 60 days ago → score ≈ 0.11 (will be archived)
    """
    try:
        created_at = datetime.fromisoformat(timestamp_str)
        days_old   = (datetime.now() - created_at).days
    except Exception:
        days_old   = 0

    access_bonus = 1 + (0.05 * access_count)
    score = importance * math.exp(-config.DECAY_LAMBDA * days_old) * access_bonus
    return round(score, 4)


def archive_memory(memory_id):
    """
    Move a memory to the archive table instead of deleting it permanently.
    This lets us keep a record without cluttering active retrieval.
    """
    conn = get_connection()

    # Get the memory before deleting
    memory = conn.execute(
        "SELECT * FROM memories WHERE id = ?", (memory_id,)
    ).fetchone()

    if not memory:
        conn.close()
        return

    # Create archive table if it doesn't exist yet
    conn.execute("""
        CREATE TABLE IF NOT EXISTS archived_memories (
            id               INTEGER PRIMARY KEY,
            session_id       TEXT,
            memory_text      TEXT,
            category         TEXT,
            importance_score REAL,
            access_count     INTEGER,
            original_timestamp TEXT,
            archived_at      TEXT
        )
    """)

    # Insert into archive
    conn.execute("""
        INSERT INTO archived_memories
            (id, session_id, memory_text, category, importance_score,
             access_count, original_timestamp, archived_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        memory["id"],
        memory["session_id"],
        memory["memory_text"],
        memory["category"],
        memory["importance_score"],
        memory["access_count"],
        memory["timestamp"],
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()


def run_decay_cycle(session_id):
    """
    Run a full decay cycle for a session.

    For each memory:
    1. Calculate its current decay score
    2. If score is below threshold → archive it and remove from active DB
    3. If score is fine → keep it, just update its score in SQLite

    Returns a summary dict of what happened.
    """
    memories = get_all_memories(session_id)

    if not memories:
        return {"checked": 0, "archived": 0, "kept": 0}

    archived_count = 0
    kept_count     = 0

    for memory in memories:
        decay_score = calculate_decay_score(
            importance    = memory["importance_score"],
            timestamp_str = memory["timestamp"],
            access_count  = memory["access_count"]
        )

        if decay_score < config.IMPORTANCE_THRESHOLD:
            # Memory has decayed too much — archive and remove
            print(f"[Decay] Archiving memory {memory['id']}: '{memory['memory_text'][:50]}...' (score: {decay_score})")

            archive_memory(memory["id"])
            delete_memory(memory["id"])
            delete_memory_from_vector_store(memory["id"])
            archived_count += 1

        else:
            # Memory is still relevant — update its score in SQLite
            conn = get_connection()
            conn.execute("""
                UPDATE memories
                SET importance_score = ?
                WHERE id = ?
            """, (decay_score, memory["id"]))
            conn.commit()
            conn.close()
            kept_count += 1

    summary = {
        "checked":  len(memories),
        "archived": archived_count,
        "kept":     kept_count
    }

    print(f"[Decay] Cycle complete — checked: {summary['checked']}, kept: {summary['kept']}, archived: {summary['archived']}")
    return summary


def get_archived_memories(session_id):
    """
    Retrieve all archived memories for a session.
    Useful for the dashboard to show memory history.
    """
    conn = get_connection()

    # Make sure table exists before querying
    conn.execute("""
        CREATE TABLE IF NOT EXISTS archived_memories (
            id               INTEGER PRIMARY KEY,
            session_id       TEXT,
            memory_text      TEXT,
            category         TEXT,
            importance_score REAL,
            access_count     INTEGER,
            original_timestamp TEXT,
            archived_at      TEXT
        )
    """)

    rows = conn.execute("""
        SELECT * FROM archived_memories
        WHERE session_id = ?
        ORDER BY archived_at DESC
    """, (session_id,)).fetchall()
    conn.close()

    return [dict(r) for r in rows]