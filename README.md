# 🧠 Adaptive Memory Layer for LLMs

An intelligent memory management system that reduces LLM token usage by replacing "send the entire conversation history" with semantic memory retrieval, decay-based forgetting, and automatic summarization.

## The Problem

Most LLM chat applications send the **entire conversation history** with every request. As conversations grow:

- Token usage and API costs increase linearly (or worse)
- Response latency increases
- Most of that history is irrelevant to the current question
- Eventually you hit context window limits

## The Solution

Instead of:
```
User Query + Entire Conversation History → LLM
```

This system does:
```
User Query → Memory Retrieval Engine → [Relevant Memories + Recent Messages + Summary] → LLM
```

The LLM receives only what's actually relevant to the current question — not everything that's ever been said.

## Architecture

```
User Query
    ↓
Memory Retrieval Engine (semantic search via ChromaDB)
    ↓
┌──────────────────┬──────────────────┬──────────────────────┐
│ Relevant Memories│ Recent Messages  │ Conversation Summary │
└──────────────────┴──────────────────┴──────────────────────┘
    ↓
Prompt Construction Engine (token-budgeted assembly)
    ↓
LLM (Gemini 2.5 Flash)
    ↓
Response → Memory Extraction Engine → stored back for future retrieval
```

### Core Components

| Component | Responsibility |
|---|---|
| **Memory Extraction Engine** | After every turn, extracts structured facts (category, importance) using an LLM call |
| **Memory Database** | SQLite for structured metadata, ChromaDB for vector embeddings |
| **Semantic Retrieval** | Embeds the query and finds the top-k most relevant memories via cosine similarity |
| **Conversation Summarizer** | Compresses every 50 messages into a ~500 token rolling summary |
| **Decay Engine** | Decays memory relevance over time: `score = importance × e^(-λ × days_old) × access_bonus`; low-scoring memories are archived |
| **Prompt Construction Engine** | Assembles system instructions + summary + memories + recent turns + query within a fixed token budget |
| **Evaluation Framework** | Compares Full History vs Summary-Only vs Adaptive Memory across token usage, cost, and latency |

## Results

Measured across 5 representative queries on a real conversation session:

| Approach | Avg Tokens | Notes |
|---|---|---|
| Full History | *(your number)* | Sends everything, every time |
| Summary Only | *(your number)* | Cheap, but loses specific facts |
| **Adaptive Memory** | *(your number)* | **~XX% fewer tokens** than full history |

Full evaluation data: [`eval/results/evaluation_results.csv`](eval/results/evaluation_results.csv)
Interactive chart: [`eval/results/token_comparison_chart.html`](eval/results/token_comparison_chart.html)

## Tech Stack

- **Frontend:** Streamlit
- **LLM:** Gemini 2.5 Flash (`google-generativeai`)
- **Vector DB:** ChromaDB
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Structured storage:** SQLite
- **Visualization:** Plotly

## Project Structure

```
adaptive-memory-llm/
├── app.py                   # Streamlit entry point
├── config.py                # Central configuration
├── core/
│   ├── memory_extractor.py  # Extracts facts from conversation turns
│   ├── memory_retriever.py  # Semantic + decay-weighted retrieval
│   ├── prompt_builder.py    # Assembles token-budgeted prompts
│   ├── summarizer.py        # Compresses old conversation chunks
│   └── decay.py             # Memory aging and archival
├── db/
│   ├── sqlite_store.py      # Structured storage (messages, memories, summaries)
│   └── vector_store.py      # ChromaDB embedding storage and search
├── ui/
│   ├── chat_tab.py          # Chat interface
│   └── dashboard_tab.py     # Analytics dashboard
└── eval/
    ├── metrics.py           # Per-query comparison logic
    └── run_eval.py          # Multi-query evaluation runner
```

## Setup

1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\Activate.ps1   # Windows PowerShell
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Get a [Gemini API key](https://aistudio.google.com) and add it to a `.env` file:
   ```
   GEMINI_API_KEY=your_key_here
   ```

4. Run the app:
   ```bash
   streamlit run app.py
   ```

5. (Optional) Run the evaluation suite:
   ```bash
   python -m eval.run_eval
   ```

## How It Works — Example

**User:** "I am a third-year AIML student planning to pursue a master's degree in the USA."

**Extracted memories:**
```json
{"category": "education", "memory": "Third-year AIML student", "importance": 0.95}
{"category": "goals", "memory": "Plans to pursue masters in the USA", "importance": 0.92}
```

**Later, user asks:** "Help me prepare for graduate school applications."

The system retrieves the education and goals memories above via semantic search — ignoring any unrelated topics discussed in between — and includes only those in the prompt, alongside the last 10 raw messages and the rolling summary.

## Future Scope

- **Hierarchical memory tiers** (working / short-term / long-term / archive) inspired by human cognitive memory models, with promotion/demotion rules based on access frequency and importance
- Multi-user authentication and persistent sessions
- LLM-agnostic adapter layer (swap Gemini for OpenAI/Claude without touching core logic)
- Memory deduplication and merging for near-identical facts
- Configurable decay curves per memory category

## Author

Sahil — B.Tech AI & ML, Dwarkadas J. Sanghvi College of Engineering