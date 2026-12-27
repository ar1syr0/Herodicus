# Import Path for safe cross-platform filesystem path handling
from pathlib import Path

# Resolve the project root folder (parent of src/), i.e., ~/Desktop/Project -  Herodicus
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder where you drop official first-aid PDF manuals
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
# Folder where ChromaDB persists vector embeddings on disk
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
# File path to the JSON evaluation scenarios
EVAL_FILE = BASE_DIR / "eval" / "test_cases.json"
# Name of the ChromaDB collection storing Herodicus document chunks
COLLECTION_NAME = "herodicus_first_aid"

# Primary local LLM sized for an 8GB unified-memory MacBook Air
LLM_MODEL = "gemma3:4b"
# Local embedding model used to vectorize chunks and queries for semantic RAG search
EMBED_MODEL = "nomic-embed-text"

# Cap context window to 4096 tokens so KV cache stays small on 8GB RAM
LLM_NUM_CTX = 4096
# Cap maximum generated tokens so answers stay concise and fast
LLM_NUM_PREDICT = 400
# Set temperature to 0.0 for deterministic, repeatable safety-focused outputs
LLM_TEMPERATURE = 0.0

# Split PDFs into ~500-character chunks so instructions stay focused and readable
CHUNK_SIZE = 500
# Overlap consecutive chunks by 75 characters so sentences/steps aren't cut in half
CHUNK_OVERLAP = 75
# Retrieve the top 3 most similar chunks (fewer tokens = faster prefill on 8GB RAM)
TOP_K = 3
# Allow at most 1 automatic query-rewrite retry to keep latency low on edge hardware
MAX_RETRIES = 1
# Minimum relevance score (0.0 to 1.0) required before trusting retrieved chunks
MIN_RELEVANCE_SCORE = 0.25