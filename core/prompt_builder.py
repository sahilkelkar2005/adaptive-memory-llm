import tiktoken
import config
from core.memory_retriever import retrieve_relevant_memories
from core.summarizer import get_conversation_context
from db.sqlite_store import get_recent_messages


# Use tiktoken to count tokens accurately
tokenizer = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    """Count the number of tokens in a string."""
    return len(tokenizer.encode(text))


def format_memories_block(memories):
    """
    Format retrieved memories into a readable block for the prompt.
    """
    if not memories:
        return ""

    lines = ["## What I remember about you:"]
    for mem in memories:
        category = mem["category"].upper()
        text     = mem["text"]
        score    = round(mem["combined_score"], 2)
        lines.append(f"- [{category}] {text} (relevance: {score})")

    return "\n".join(lines)


def format_recent_messages_block(messages):
    """
    Format recent messages into a readable block for the prompt.
    """
    if not messages:
        return ""

    lines = ["## Recent conversation:"]
    for msg in messages:
        role    = "You" if msg["role"] == "user" else "Assistant"
        content = msg["content"]
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def build_prompt(session_id, user_query):
    """
    Build the full prompt for the LLM using adaptive memory.

    Structure:
    [System Instructions]
    [Conversation Summary]     ← compressed old history
    [Relevant Memories]        ← semantically retrieved facts
    [Recent Messages]          ← last N raw turns
    [Current User Query]       ← what the user just asked

    All sections are included only if they fit within MAX_PROMPT_TOKENS.

    Returns:
        prompt        : the full assembled prompt string
        metadata      : dict with token counts for each section (for dashboard)
    """

    # ── Section 1: System instructions ───────────────────────
    system_block = """You are a helpful, intelligent assistant with memory.
You remember important things about the user from past conversations.
Use the context provided below to give personalized, relevant responses.
Be concise and natural — don't explicitly mention that you're using memory."""

    # ── Section 2: Conversation summary ──────────────────────
    summary_text   = get_conversation_context(session_id)
    summary_block  = ""
    if summary_text:
        summary_block = f"## Conversation summary so far:\n{summary_text}"

    # ── Section 3: Relevant memories ─────────────────────────
    memories       = retrieve_relevant_memories(user_query, session_id)
    memories_block = format_memories_block(memories)

    # ── Section 4: Recent messages ────────────────────────────
    recent_msgs    = get_recent_messages(session_id, limit=config.MAX_RECENT_MESSAGES)
    recent_block   = format_recent_messages_block(recent_msgs)

    # ── Section 5: Current query ──────────────────────────────
    query_block    = f"## Current question:\nUser: {user_query}"

    # ── Token counting ────────────────────────────────────────
    system_tokens  = count_tokens(system_block)
    summary_tokens = count_tokens(summary_block)
    memory_tokens  = count_tokens(memories_block)
    recent_tokens  = count_tokens(recent_block)
    query_tokens   = count_tokens(query_block)

    total_tokens   = (system_tokens + summary_tokens +
                      memory_tokens + recent_tokens + query_tokens)

    # ── Token budget enforcement ──────────────────────────────
    # If we're over budget, trim recent messages first
    # (memories and summary are more valuable than raw recent messages)
    if total_tokens > config.MAX_PROMPT_TOKENS:
        print(f"[Prompt Builder] Over budget ({total_tokens} tokens). Trimming recent messages...")

        # Try with fewer recent messages
        for limit in [8, 6, 4, 2]:
            trimmed_msgs  = get_recent_messages(session_id, limit=limit)
            recent_block  = format_recent_messages_block(trimmed_msgs)
            recent_tokens = count_tokens(recent_block)
            total_tokens  = (system_tokens + summary_tokens +
                             memory_tokens + recent_tokens + query_tokens)

            if total_tokens <= config.MAX_PROMPT_TOKENS:
                print(f"[Prompt Builder] Trimmed to {limit} recent messages. Now at {total_tokens} tokens.")
                break

    # ── Assemble final prompt ─────────────────────────────────
    sections = [system_block]

    if summary_block:
        sections.append(summary_block)
    if memories_block:
        sections.append(memories_block)
    if recent_block:
        sections.append(recent_block)

    sections.append(query_block)

    final_prompt = "\n\n".join(sections)

    # ── Metadata for dashboard ────────────────────────────────
    metadata = {
        "total_tokens":    total_tokens,
        "system_tokens":   system_tokens,
        "summary_tokens":  summary_tokens,
        "memory_tokens":   memory_tokens,
        "recent_tokens":   recent_tokens,
        "query_tokens":    query_tokens,
        "memories_used":   len(memories),
        "messages_used":   len(recent_msgs),
        "under_budget":    total_tokens <= config.MAX_PROMPT_TOKENS
    }

    return final_prompt, metadata