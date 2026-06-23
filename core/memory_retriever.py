import math
from datetime import datetime
from db.vector_store import search_memories
from db.sqlite_store import get_all_memories, update_memory_access
import config


def calculate_decay_score(importance, timestamp_str, access_count):
    """
    Calculate effective memory score after applying time decay.

    Formula: effective_score = importance × e^(-λ × days_old) × access_bonus

    - importance    : original importance score (0 to 1)
    - days_old      : how many days since memory was created
    - access_bonus  : frequently accessed memories decay slower
    """
    try:
        created_at = datetime.fromisoformat(timestamp_str)
        days_old   = (datetime.now() - created_at).days
    except Exception:
        days_old   = 0

    # Access bonus: each retrieval slightly slows decay
    access_bonus = 1 + (0.05 * access_count)

    decay_score = importance * math.exp(-config.DECAY_LAMBDA * days_old) * access_bonus
    return round(decay_score, 4)


def retrieve_relevant_memories(query, session_id, top_k=None):
    """
    Retrieve the most relevant memories for a given query.

    Steps:
    1. Semantic search via ChromaDB (finds meaning-similar memories)
    2. Pull full metadata from SQLite
    3. Apply decay scoring
    4. Re-rank by final score
    5. Update access count for retrieved memories
    6. Return top_k results
    """
    if top_k is None:
        top_k = config.TOP_K_MEMORIES

    # Step 1: semantic search
    vector_results = search_memories(
        query_text=query,
        session_id=session_id,
        top_k=top_k * 2  # fetch extra so decay re-ranking has room to work
    )

    if not vector_results:
        return []

    # Step 2: pull all SQLite memories for decay metadata
    all_sqlite_memories = get_all_memories(session_id)
    sqlite_map = {str(m["id"]): m for m in all_sqlite_memories}

    # Step 3 & 4: apply decay and re-rank
    scored_memories = []
    for result in vector_results:
        mem_id    = result["id"]
        sqlite_mem = sqlite_map.get(mem_id)

        if not sqlite_mem:
            continue

        decay_score = calculate_decay_score(
            importance    = sqlite_mem["importance_score"],
            timestamp_str = sqlite_mem["timestamp"],
            access_count  = sqlite_mem["access_count"]
        )

        # Combined score: 60% semantic similarity + 40% decay score
        combined_score = (0.6 * result["score"]) + (0.4 * decay_score)

        scored_memories.append({
            "id":            mem_id,
            "text":          result["text"],
            "category":      sqlite_mem["category"],
            "importance":    sqlite_mem["importance_score"],
            "decay_score":   decay_score,
            "combined_score": combined_score,
            "access_count":  sqlite_mem["access_count"],
            "timestamp":     sqlite_mem["timestamp"]
        })

    # Sort by combined score
    scored_memories.sort(key=lambda x: x["combined_score"], reverse=True)

    # Take only top_k
    top_memories = scored_memories[:top_k]

    # Step 5: update access count for retrieved memories
    for mem in top_memories:
        update_memory_access(int(mem["id"]))

    return top_memories