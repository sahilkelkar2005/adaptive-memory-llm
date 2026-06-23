import os
from dotenv import load_dotenv

# Load the .env file so GEMINI_API_KEY becomes available
load_dotenv()

# ── Gemini API ────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL   = "models/gemini-2.5-flash"

# ── Memory settings ───────────────────────────────────────────
MAX_RECENT_MESSAGES   = 10     # How many raw recent turns to include in prompt
TOP_K_MEMORIES        = 5      # How many memories to retrieve per query
IMPORTANCE_THRESHOLD  = 0.4    # Memories below this score are ignored
DECAY_LAMBDA          = 0.01   # How fast memories lose relevance over time

# ── Summarization ─────────────────────────────────────────────
SUMMARIZE_EVERY_N_MESSAGES = 50   # Summarize after every 50 messages
SUMMARY_MAX_TOKENS         = 500  # Target length of each summary

# ── Prompt budget ─────────────────────────────────────────────
MAX_PROMPT_TOKENS = 3000   # Total token limit for constructed prompt

# ── Paths ─────────────────────────────────────────────────────
DB_PATH        = "memory.db"     # SQLite database file
CHROMA_PATH    = "chroma_db"     # ChromaDB folder
CHROMA_COLLECTION = "memories"   # Collection name inside ChromaDB

# ── Embeddings ────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Sentence transformer model