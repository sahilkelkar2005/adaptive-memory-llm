import chromadb
from sentence_transformers import SentenceTransformer
import config

# Load the embedding model once when this file is imported
# This avoids reloading it on every function call
print("Loading embedding model...")
embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
print("Embedding model loaded.")

# Initialize ChromaDB client with persistent storage
chroma_client = chromadb.PersistentClient(path=config.CHROMA_PATH)

# Get or create the memories collection
collection = chroma_client.get_or_create_collection(
    name=config.CHROMA_COLLECTION,
    metadata={"hnsw:space": "cosine"}  # use cosine similarity for search
)


def embed_text(text):
    """Convert text into an embedding vector."""
    return embedding_model.encode(text).tolist()


def add_memory_to_vector_store(memory_id, memory_text, metadata=None):
    """
    Add a memory to ChromaDB.
    memory_id   — must match the SQLite row ID so we can link them
    memory_text — the actual memory string
    metadata    — dict with category, importance, session_id etc.
    """
    if metadata is None:
        metadata = {}

    embedding = embed_text(memory_text)

    collection.add(
        ids=[str(memory_id)],
        embeddings=[embedding],
        documents=[memory_text],
        metadatas=[metadata]
    )


def search_memories(query_text, session_id, top_k=None):
    """
    Search for the most relevant memories for a given query.
    Returns a list of dicts with memory text, score, and metadata.
    """
    if top_k is None:
        top_k = config.TOP_K_MEMORIES

    query_embedding = embed_text(query_text)

    # Check how many memories exist for this session first
    # ChromaDB will error if you request more results than exist
    total = collection.count()
    if total == 0:
        return []

    actual_top_k = min(top_k, total)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=actual_top_k,
        where={"session_id": session_id},  # only this session's memories
        include=["documents", "metadatas", "distances"]
    )

    # Package results into clean dicts
    memories = []
    for i in range(len(results["ids"][0])):
        memories.append({
            "id":         results["ids"][0][i],
            "text":       results["documents"][0][i],
            "metadata":   results["metadatas"][0][i],
            "score":      1 - results["distances"][0][i]  # convert distance to similarity
        })

    # Sort by similarity score, highest first
    memories.sort(key=lambda x: x["score"], reverse=True)
    return memories


def delete_memory_from_vector_store(memory_id):
    """Remove a memory from ChromaDB by its ID."""
    collection.delete(ids=[str(memory_id)])


def get_collection_count():
    """Return total number of memories in ChromaDB."""
    return collection.count()