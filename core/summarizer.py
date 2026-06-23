import google.generativeai as genai
import config
from db.sqlite_store import (
    get_recent_messages,
    get_message_count,
    save_summary,
    get_latest_summary
)

# Configure Gemini
genai.configure(api_key=config.GEMINI_API_KEY)
model = genai.GenerativeModel(config.GEMINI_MODEL)


SUMMARIZATION_PROMPT = """
You are a conversation summarizer. Compress the conversation below into a concise summary.

Rules:
- Keep all important facts about the user (goals, preferences, projects, background)
- Keep key decisions or conclusions reached
- Remove filler, greetings, repetition, and casual chitchat
- Write in third person (e.g. "The user mentioned...")
- Target length: 3 to 5 sentences maximum
- Do not add any commentary, just the summary

Conversation to summarize:
"""


def should_summarize(session_id):
    """
    Returns True if the session has enough messages to trigger summarization.
    Triggered every SUMMARIZE_EVERY_N_MESSAGES messages.
    """
    count = get_message_count(session_id)
    return count > 0 and count % config.SUMMARIZE_EVERY_N_MESSAGES == 0


def summarize_conversation(session_id):
    """
    Summarize the conversation for a session and save to database.
    Returns the summary text, or None if summarization failed.
    """
    # Get all messages for context (up to the last 50)
    messages = get_recent_messages(
        session_id=session_id,
        limit=config.SUMMARIZE_EVERY_N_MESSAGES
    )

    if not messages:
        return None

    # Format messages into readable conversation text
    conversation_text = ""
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        conversation_text += f"{role}: {msg['content']}\n\n"

    full_prompt = SUMMARIZATION_PROMPT + conversation_text

    try:
        response = model.generate_content(full_prompt)
        summary_text = response.text.strip()

        # Calculate message range for record keeping
        total_count  = get_message_count(session_id)
        range_start  = max(1, total_count - config.SUMMARIZE_EVERY_N_MESSAGES)
        message_range = f"{range_start}-{total_count}"

        # Save to database
        save_summary(
            session_id=session_id,
            summary_text=summary_text,
            message_range=message_range
        )

        print(f"[Summarizer] Summary saved for messages {message_range}")
        return summary_text

    except Exception as e:
        print(f"[Summarizer] Error: {e}")
        return None


def get_conversation_context(session_id):
    """
    Returns the latest summary for a session.
    Used by the prompt builder to include conversation history context.
    """
    summary = get_latest_summary(session_id)
    if summary:
        return summary["summary"]
    return None