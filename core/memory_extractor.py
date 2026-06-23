import json
import google.generativeai as genai
import config
from db.sqlite_store import save_memory
from db.vector_store import add_memory_to_vector_store

# Configure Gemini
genai.configure(api_key=config.GEMINI_API_KEY)
model = genai.GenerativeModel(config.GEMINI_MODEL)


EXTRACTION_PROMPT = """
You are a memory extraction system. Analyze the conversation below and extract important, reusable facts about the user.

Rules:
- Only extract facts that would be useful in future conversations
- Ignore casual chitchat, greetings, and one-time questions
- Focus on: personal info, goals, preferences, projects, education, career, skills
- Return ONLY a JSON array, no explanation, no markdown, no backticks
- If nothing important exists, return an empty array: []

Importance scoring guide:
- 0.9 to 1.0 : life goals, career plans, identity (name, profession)
- 0.7 to 0.9 : education, long-term projects, strong preferences
- 0.5 to 0.7 : skills, tools used, medium-term interests
- 0.3 to 0.5 : casual preferences, minor details
- Below 0.3  : do not extract

Output format (strictly follow this):
[
  {
    "category": "category_name",
    "memory": "concise fact about the user",
    "importance": 0.85
  }
]

Valid categories: education, career, personal, projects, preferences, skills, goals, health, finance, relationships

Conversation to analyze:
"""


def extract_memories(session_id, user_message, assistant_message):
    """
    Extract memories from a single conversation turn.
    Saves them to SQLite and ChromaDB automatically.
    Returns list of extracted memories.
    """

    # Build the conversation text to send to Gemini
    conversation_text = f"User: {user_message}\nAssistant: {assistant_message}"

    full_prompt = EXTRACTION_PROMPT + conversation_text

    try:
        response = model.generate_content(full_prompt)
        raw_text = response.text.strip()

        # Clean up in case Gemini adds markdown fences anyway
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        raw_text = raw_text.strip()

        # Parse the JSON
        memories = json.loads(raw_text)

        if not isinstance(memories, list):
            return []

        # Save each memory to both databases
        saved = []
        for mem in memories:
            # Validate required fields exist
            if not all(k in mem for k in ["category", "memory", "importance"]):
                continue

            # Skip low importance memories
            if mem["importance"] < config.IMPORTANCE_THRESHOLD:
                continue

            # Save to SQLite first to get the row ID
            save_memory(
                session_id=session_id,
                memory_text=mem["memory"],
                category=mem["category"],
                importance_score=mem["importance"]
            )

            # Get the ID of the row we just inserted
            from db.sqlite_store import get_connection
            conn = get_connection()
            memory_id = conn.execute(
                "SELECT id FROM memories ORDER BY id DESC LIMIT 1"
            ).fetchone()[0]
            conn.close()

            # Save to ChromaDB with metadata
            add_memory_to_vector_store(
                memory_id=memory_id,
                memory_text=mem["memory"],
                metadata={
                    "session_id":  session_id,
                    "category":    mem["category"],
                    "importance":  mem["importance"]
                }
            )

            saved.append(mem)

        return saved

    except json.JSONDecodeError:
        # Gemini returned something we couldn't parse — skip silently
        print("[Memory Extractor] Could not parse Gemini response as JSON.")
        return []

    except Exception as e:
        print(f"[Memory Extractor] Error: {e}")
        return []