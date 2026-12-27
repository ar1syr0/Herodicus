# Defer annotation evaluation for Python 3.9 compatibility
from __future__ import annotations

# Import lru_cache so the ChromaDB handle is created once and reused across queries
from functools import lru_cache

# Import Chroma wrapper to persist and search local vector embeddings
from langchain_chroma import Chroma
# Import PyPDFLoader to extract text and page numbers from PDF manuals
from langchain_community.document_loaders import PyPDFLoader
# Import base Embeddings interface so we can add nomic-embed-text prefixes
from langchain_core.embeddings import Embeddings
# Import OllamaEmbeddings to call the local nomic-embed-text model
from langchain_ollama import OllamaEmbeddings
# Import text splitter that respects boundaries before falling back to characters
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import central configuration constants
from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBED_MODEL,
    RAW_DATA_DIR,
)

# Small batch size to avoid Ollama runner OOM/EOF on 8GB unified memory
BATCH_SIZE = 16
# Conservative character cap (~300-450 tokens) to stay well inside nomic-embed-text limits
MAX_CHUNK_CHARS = 1200


# Custom embeddings wrapper that adds task prefixes required by nomic-embed-text
class PrefixedOllamaEmbeddings(Embeddings):
    # Initialize the underlying local Ollama embedding client
    def __init__(self, model: str = EMBED_MODEL) -> None:
        self._client = OllamaEmbeddings(model=model)

    # Prefix every document chunk with "search_document:" before embedding
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"search_document: {text}" for text in texts]
        return self._client.embed_documents(prefixed)

    # Prefix every user query with "search_query:" before embedding
    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(f"search_query: {text}")


# Strip control characters/nulls and keep printable ASCII + standard Unicode punctuation
def _clean_text(text: str) -> str:
    cleaned = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    return " ".join(cleaned.split()).strip()


# Cache and reuse the persistent local ChromaDB collection across queries
@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    embeddings = PrefixedOllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


# Load PDFs from data/raw/, clean & chunk them, and index with per-chunk fallback
def build_vector_store() -> None:
    # Ensure input and output folders exist before reading/writing
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # Find all PDF files sorted deterministically
    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {RAW_DATA_DIR}. Add official first-aid PDFs and re-run.")
        return

    # Load and sanitize pages one PDF at a time
    pages = []
    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        loaded = loader.load()
        for doc in loaded:
            cleaned = _clean_text(doc.page_content)
            # Skip blank or image-only pages
            if not cleaned:
                continue
            doc.page_content = cleaned
            doc.metadata["source_file"] = pdf_path.name
            doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1
            pages.append(doc)

    # Split sanitized pages into chunks sized for a small 4B model's context window
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    raw_chunks = splitter.split_documents(pages)

    # Filter out tiny/empty chunks and cap extreme single-chunk lengths
    chunks = []
    for chunk in raw_chunks:
        text = _clean_text(chunk.page_content)
        if len(text) < 20:
            continue
        chunk.page_content = text[:MAX_CHUNK_CHARS]
        chunks.append(chunk)

    if not chunks:
        print("No extractable text chunks found (PDFs may be scanned images).")
        return

    # Reuse the cached Chroma store handle
    store = get_vector_store()

    # Add chunks in small batches with per-chunk fallback on failure
    indexed = 0
    skipped = 0
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        try:
            store.add_documents(batch)
            indexed += len(batch)
        except Exception:
            # Isolate the offending chunk inside a failed batch instead of aborting
            for doc in batch:
                try:
                    store.add_documents([doc])
                    indexed += 1
                except Exception as doc_exc:
                    skipped += 1
                    src = doc.metadata.get("source_file")
                    pg = doc.metadata.get("page_number")
                    print(f"Skipped chunk ({src} p.{pg}): {doc_exc}")

    print(
        f"Indexed {indexed}/{len(chunks)} chunks "
        f"(skipped {skipped}) from {len(pages)} pages into {CHROMA_DIR}."
    )


# Allow running ingestion directly via: python -m src.ingest
if __name__ == "__main__":
    build_vector_store()