# Herodicus

Offline-first, safety-gated first aid assistant built after my RAG & Agentic AI course—engineered to run locally on an **8GB (Unified RAM)**.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-gemma3%3A4b-000000)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Local%20Vector%20DB-FF6F00)
![Gradio](https://img.shields.io/badge/Gradio-Web%20UI-F97316)

> ⚠️ **Not medical advice:** Portfolio/educational guideline navigator only. In a life-threatening UK emergency, call **999** immediately (**111** for urgent non-emergency care).

---

## Why I Built It

- ** Real capstone beyond notebooks:** Built after completing my RAG & Agentic AI course to solve a constraint-heavy offline problem instead of relying on cloud APIs.
- ** 0ms safety first:** Red-flag phrases bypass the LLM completely so *"he collapsed and is not breathing"* gets immediate 999 steps.
- ** Cited or refused:** Routine answers stay grounded in local PDFs with file/page citations; out-of-scope questions refuse cleanly.
- ** 8GB RAM discipline:** Cached clients, `TOP_K=3`, capped tokens, and skipped query rewrites on clear 5+ word prompts.
- ** Self-documenting code:** I added inline comments on almost every line across the codebase as a personal reference guide while revising RAG and LangGraph patterns.

---

## Demo (Terminal + UI)

![Herodicus terminal and Gradio UI answering a first-aid question](assets/herodicus-demo.png)


---

## Structure & Schema

### Folder & File Structure

```text
Project -  Herodicus/
├── README.md                  # Project overview, badges, architecture, links
├── requirements.txt           # Locked Python dependencies
├── assets/
│   └── herodicus-demo.png     # Combined terminal + UI screenshot
├── app.py                     # Local Gradio UI + schema patch + latency readout
├── data/
│   ├── raw/                   # Local first-aid PDFs (gitignored)
│   └── chroma_db/             # Persistent ChromaDB index (gitignored)
├── eval/
│   └── test_cases.json        # Emergency, RAG, and refusal regression cases
└── src/
    ├── config.py              # Paths, models, RAM/token caps, thresholds
    ├── triage.py              # 0ms deterministic regex safety gate
    ├── prompts.py             # Rewrite & strict grounding prompts
    ├── ingest.py              # PDF sanitizer, batched embeddings, cached Chroma
    └── graph.py               # LangGraph StateGraph, routing, MemorySaver
```

### Architecture & Data Flow Schema

```text
[User Query + thread_id]
          │
          ▼
   ┌─────────────┐     YES      ┌──────────────────────┐
   │ src/triage  │─────────────►│ 0ms Emergency Banner │──► [UI / Caller]
   │  (regex)    │              │ (no LLM, 999 steps)  │
   └──────┬──────┘              └──────────────────────┘
          │ NO
          ▼
   ┌─────────────┐  <5 words / retry   ┌──────────────┐
   │ Rewrite?    │────────────────────►│ gemma3:4b    │
   │ (src/graph) │                     │ (rewrite)    │
   └──────┬──────┘                     └──────┬───────┘
          │ clear 5+ words                  │
          ▼◄────────────────────────────────┘
   ┌─────────────────────────────────────────┐
   │ src/ingest (lru_cache) -> ChromaDB      │
   │ nomic-embed-text ("search_query:")      │
   └────────────────────┬────────────────────┘
                        ▼
   ┌─────────────────────────────────────────┐
   │ Grade Score (MIN_RELEVANCE_SCORE=0.25)  │
   └──┬───────────────────┬───────────────┬──┘
      │ >= threshold    │ < & retry<1 │ empty / 0.0
      ▼                   ▼               ▼
┌───────────┐      (loop to rewrite) ┌────────────┐
│ gemma3:4b │                        │ Refusal    │
│ + cites   │                        │ (111 / 999)│
└─────┬─────┘                        └─────┬──────┘
      └──────────────────┬─────────────────┘
                         ▼
               [MemorySaver Checkpointer]
```

---

## Stack & Model Choices

- ** Ollama + `gemma3:4b`** — Strong instruction following at ~3.3 GB without pushing an 8GB MacBook Air into heavy swap.  
  ![Ollama](https://img.shields.io/badge/Ollama-Local-000000) ![gemma3:4b](https://img.shields.io/badge/LLM-gemma3%3A4b-4285F4)
- ** `nomic-embed-text`** — Compact local embeddings (~274 MB) using `search_document:` and `search_query:` task prefixes.  
  ![Embeddings](https://img.shields.io/badge/Embeddings-nomic--embed--text-0EA5E9)
- ** ChromaDB** — Embedded disk persistence with zero Docker overhead, kept warm via `lru_cache`.  
  ![Chroma](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00)
- ** LangGraph** — Explicit conditional routing, single rewrite retry, and `MemorySaver` session state.  
  ![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-10B981)

---

## Codebase

-  [`src/triage.py`](./src/triage.py) — Deterministic 0ms regex red-flag gate for cardiac arrest, chest pain, bleeding, choking, anaphylaxis, and stroke.  
  ![Regex Gate](https://img.shields.io/badge/Safety-0ms%20Triage-DC2626)
-  [`src/ingest.py`](./src/ingest.py) — Sanitizes PDF text, caps chunk length, embeds in batches of 16 with per-chunk fallback (`1,194` chunks across `372` pages), and caches Chroma.  
  ![Ingestion](https://img.shields.io/badge/Pipeline-Batched%20Ingest-6366F1)
-  [`src/graph.py`](./src/graph.py) — `StateGraph` workflow, cached `ChatOllama`, conditional routing, refusal node, and `MemorySaver`.  
  ![Graph](https://img.shields.io/badge/Workflow-StateGraph-10B981)
-  [`src/prompts.py`](./src/prompts.py) — Strict grounding and query-rewriting prompts.
-  [`src/config.py`](./src/config.py) — Paths, model names, `num_ctx`, `num_predict`, chunking, and thresholds.
-  [`app.py`](./app.py) — Local Gradio UI with urgency banner, latency readout, quick scenarios, and `gradio_client` schema patch.  
  ![UI](https://img.shields.io/badge/UI-Gradio-F97316)
-  [`eval/test_cases.json`](./eval/test_cases.json) — Emergency, RAG, and refusal test cases.

---

##  Run It Offline

```bash
ollama pull gemma3:4b && ollama pull nomic-embed-text
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Drop text-selectable PDFs into data/raw/
python -m src.ingest
python app.py
```

---

## 🔧 War Stories & Fixes

- **Python 3.9 typing:** LangGraph's `get_type_hints()` rejects `str | None` at runtime—used `Optional[str]` in [`src/graph.py`](./src/graph.py).
- **AES PDFs & `/tokenize` EOFs:** Installed `cryptography>=3.1`, stripped control chars, capped chunks to 1,200 chars, and added per-chunk fallback (`1,194/1,194` chunks indexed).
- **Gradio + Pydantic 2.13:** Guarded `_json_schema_to_python_type` in [`app.py`](./app.py) and launched with `show_api=False`.
