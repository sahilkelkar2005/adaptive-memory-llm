import time
import tiktoken
import config
from db.sqlite_store import get_recent_messages, get_message_count
from core.summarizer import get_conversation_context
from core.memory_retriever import retrieve_relevant_memories
from core.prompt_builder import build_prompt, count_tokens

# GPT-4 pricing used as a reference point ($ per 1K tokens)
COST_PER_1K_TOKENS = 0.03


def measure_full_history_approach(session_id, query):
    """
    Approach A: simulate sending the ENTIRE conversation history every time.
    This is the naive baseline every LLM app starts with.
    """
    start = time.time()

    all_messages = get_recent_messages(session_id, limit=10_000)  # effectively "all"
    conversation_text = ""
    for msg in all_messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        conversation_text += f"{role}: {msg['content']}\n\n"

    full_prompt = conversation_text + f"\nUser: {query}"
    tokens = count_tokens(full_prompt)
    latency = round(time.time() - start, 4)

    return {
        "approach":     "Full History",
        "total_tokens": tokens,
        "latency_sec":  latency,
        "cost_usd":     round((tokens / 1000) * COST_PER_1K_TOKENS, 5),
        "messages_included": len(all_messages)
    }


def measure_summary_only_approach(session_id, query):
    """
    Approach B: send only the rolling summary + current query.
    Cheaper than full history, but loses recent conversational nuance.
    """
    start = time.time()

    summary = get_conversation_context(session_id) or ""
    prompt = f"## Conversation summary:\n{summary}\n\n## Current question:\nUser: {query}"
    tokens = count_tokens(prompt)
    latency = round(time.time() - start, 4)

    return {
        "approach":     "Summary Only",
        "total_tokens": tokens,
        "latency_sec":  latency,
        "cost_usd":     round((tokens / 1000) * COST_PER_1K_TOKENS, 5),
        "messages_included": 0
    }


def measure_adaptive_memory_approach(session_id, query):
    """
    Approach C: your actual system — summary + relevant memories + recent turns.
    """
    start = time.time()

    prompt, metadata = build_prompt(session_id, query)
    latency = round(time.time() - start, 4)

    return {
        "approach":     "Adaptive Memory",
        "total_tokens": metadata["total_tokens"],
        "latency_sec":  latency,
        "cost_usd":     round((metadata["total_tokens"] / 1000) * COST_PER_1K_TOKENS, 5),
        "messages_included": metadata["messages_used"],
        "memories_used": metadata["memories_used"]
    }


def compare_all_approaches(session_id, query):
    """
    Run all three approaches on the same query and return a comparison.
    This is the core function run_eval.py will call.
    """
    result_a = measure_full_history_approach(session_id, query)
    result_b = measure_summary_only_approach(session_id, query)
    result_c = measure_adaptive_memory_approach(session_id, query)

    # Calculate savings of C relative to A (the realistic baseline)
    tokens_a = result_a["total_tokens"]
    tokens_c = result_c["total_tokens"]
    savings_pct = round(((tokens_a - tokens_c) / tokens_a) * 100, 1) if tokens_a > 0 else 0

    return {
        "query": query,
        "results": [result_a, result_b, result_c],
        "adaptive_savings_pct": savings_pct,
        "tokens_saved": tokens_a - tokens_c,
        "cost_saved_usd": round(result_a["cost_usd"] - result_c["cost_usd"], 5)
    }