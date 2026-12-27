# Defer annotation evaluation so forward references work cleanly on Python 3.9
from __future__ import annotations

# Import lru_cache to reuse a single ChatOllama client across graph nodes
from functools import lru_cache
# Import typing helpers (Optional is required for Python 3.9 get_type_hints() inside LangGraph)
from typing import Annotated, Literal, Optional, TypedDict

# Import Document type representing retrieved text chunks + metadata
from langchain_core.documents import Document
# Import message types for storing multi-turn chat history
from langchain_core.messages import BaseMessage, HumanMessage
# Import ChatOllama to call local gemma3:4b
from langchain_ollama import ChatOllama
# Import MemorySaver to keep conversation state across follow-up turns
from langgraph.checkpoint.memory import MemorySaver
# Import LangGraph primitives for building a stateful directed graph
from langgraph.graph import END, START, StateGraph
# Import reducer that appends new messages to state instead of overwriting them
from langgraph.graph.message import add_messages

# Import central configuration constants
from src.config import (
    LLM_MODEL,
    LLM_NUM_CTX,
    LLM_NUM_PREDICT,
    LLM_TEMPERATURE,
    MAX_RETRIES,
    MIN_RELEVANCE_SCORE,
    TOP_K,
)
# Import helper that returns the cached local ChromaDB vector store
from src.ingest import get_vector_store
# Import strict grounding and query-rewriting prompts
from src.prompts import GROUNDED_ANSWER_PROMPT, REWRITE_QUERY_PROMPT
# Import zero-latency deterministic safety gate
from src.triage import run_deterministic_triage


# Reuse one configured ChatOllama instance instead of re-instantiating per node
@lru_cache(maxsize=1)
def _get_llm() -> ChatOllama:
    return ChatOllama(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        num_ctx=LLM_NUM_CTX,
        num_predict=LLM_NUM_PREDICT,
    )


# Shared state passed between every node in the LangGraph workflow
class HerodicusState(TypedDict):
    # Conversation history appended automatically across turns
    messages: Annotated[list[BaseMessage], add_messages]
    # Original unmodified message from the user
    raw_query: str
    # Cleaned/clinical search query used for ChromaDB retrieval
    rewritten_query: str
    # True when deterministic triage detects a red-flag emergency
    is_emergency: bool
    # Emergency alert banner text if triggered (Optional for Python 3.9 compatibility)
    emergency_banner: Optional[str]
    # Hard-coded stabilization steps for emergency override
    immediate_steps: list[str]
    # List of ChromaDB Document chunks retrieved for the query
    retrieved_docs: list[Document]
    # Highest similarity/relevance score among retrieved chunks
    best_score: float
    # Counter tracking corrective query-rewrite retries (capped at MAX_RETRIES)
    retry_count: int
    # Final formatted Markdown response returned to the user
    final_answer: str
    # Deduplicated list of source citations displayed in the UI drawer
    citations: list[str]


# Convert the last few conversation messages into compact plain text for prompt context
def _format_history(messages: list[BaseMessage], limit: int = 4) -> str:
    # Slice the most recent messages so small 4B context windows stay lean
    recent = messages[-limit:]
    # Format each message as "role: content" on its own line
    return "\n".join(f"{m.type}: {m.content}" for m in recent)


# Node 1: Run 0ms deterministic red-flag triage before any LLM or vector search call
def triage_node(state: HerodicusState) -> dict:
    # Execute regex rules against the raw user query
    triage = run_deterministic_triage(state["raw_query"])
    # Store triage outputs and reset retry counter for this turn
    return {
        "is_emergency": triage.is_emergency,
        "emergency_banner": triage.banner,
        "immediate_steps": triage.immediate_steps,
        "retry_count": 0,
    }


# Node 2a: Immediately return emergency banner and hard-coded critical steps (no LLM)
def emergency_override_node(state: HerodicusState) -> dict:
    # Number each immediate stabilization step for fast scanning under stress
    steps_md = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(state["immediate_steps"]))
    # Combine bold emergency banner with numbered steps
    answer = f"**{state['emergency_banner']}**\n\n{steps_md}"
    # Return final answer and tag that the deterministic gate handled it
    return {
        "final_answer": answer,
        "citations": ["Deterministic Safety Gate (0ms Override)"],
    }


# Node 2b: Rewrite only short/vague queries or retries; skip LLM for clear questions
def rewrite_query_node(state: HerodicusState) -> dict:
    raw_query = state["raw_query"].strip()
    # Skip the extra LLM call on first pass when the user already wrote a clear query
    if state["retry_count"] == 0 and len(raw_query.split()) >= 5:
        return {"rewritten_query": raw_query}

    # Reuse the cached local gemma3:4b client
    llm = _get_llm()
    # Include short recent history for follow-up questions
    history = _format_history(state["messages"])
    # Reuse prior rewritten query on retry so the model broadens/refines it
    query_to_use = state["rewritten_query"] if state["retry_count"] > 0 else raw_query
    # Build rewrite prompt and invoke local model
    prompt = REWRITE_QUERY_PROMPT.format(history=history, query=query_to_use)
    rewritten = llm.invoke(prompt).content.strip()
    # Fall back to raw_query if the model returns an empty string
    return {"rewritten_query": rewritten or raw_query}


# Node 3: Search ChromaDB with nomic-embed-text and record scores + citations
def retrieve_node(state: HerodicusState) -> dict:
    # Reuse the cached local ChromaDB collection
    store = get_vector_store()
    # Prefer the rewritten query when available
    query = state["rewritten_query"] or state["raw_query"]
    # Fetch top-K chunks with relevance scores
    results = store.similarity_search_with_relevance_scores(query, k=TOP_K)
    # Extract Document objects
    docs = [doc for doc, _ in results]
    # Compute highest score (0.0 if empty)
    best_score = max((score for _, score in results), default=0.0)
    # Build deduplicated citation strings from metadata
    citations = sorted(
        {
            f"{d.metadata.get('source_file', 'unknown')} (p. {d.metadata.get('page_number', '?')})"
            for d in docs
        }
    )
    return {"retrieved_docs": docs, "best_score": float(best_score), "citations": citations}


# Node 4: Increment retry counter if retrieved chunks scored below threshold
def grade_relevance_node(state: HerodicusState) -> dict:
    # Trigger at most one corrective rewrite loop to protect 8GB MacBook Air latency
    if state["best_score"] < MIN_RELEVANCE_SCORE and state["retry_count"] < MAX_RETRIES:
        return {"retry_count": state["retry_count"] + 1}
    return {}


# Node 5a: Safe refusal when local manuals lack relevant guidance
def refusal_node(state: HerodicusState) -> dict:
    return {
        "final_answer": (
            "I do not have verified guidance for this situation in my local manuals. "
            "Please call **NHS 111** for urgent advice or **999** in an emergency."
        ),
        "citations": [],
    }


# Node 5b: Generate short, grounded, cited first-aid instructions using gemma3:4b
def generate_node(state: HerodicusState) -> dict:
    # Reuse the cached local gemma3:4b client
    llm = _get_llm()
    # Format retrieved chunks with source filename and page number
    context_blocks = [
        f"[{doc.metadata.get('source_file', 'unknown')} p.{doc.metadata.get('page_number', '?')}] {doc.page_content}"
        for doc in state["retrieved_docs"]
    ]
    context = "\n\n".join(context_blocks)
    # Fill strict grounding prompt
    prompt = GROUNDED_ANSWER_PROMPT.format(
        context=context,
        history=_format_history(state["messages"]),
        query=state["raw_query"],
    )
    # Invoke model and strip extra whitespace
    answer = llm.invoke(prompt).content.strip()
    return {"final_answer": answer}


# Conditional edge after triage: bypass LLM on emergencies
def route_after_triage(state: HerodicusState) -> Literal["emergency_override", "rewrite_query"]:
    return "emergency_override" if state["is_emergency"] else "rewrite_query"


# Conditional edge after grading: generate, retry rewrite once, or refuse safely
def route_after_grading(state: HerodicusState) -> Literal["rewrite_query", "generate", "refusal"]:
    # Proceed to generation if relevance passes threshold
    if state["best_score"] >= MIN_RELEVANCE_SCORE:
        return "generate"
    # Refuse immediately if the vector store returned zero documents
    if not state["retrieved_docs"]:
        return "refusal"
    # Retry once with a rewritten query if under MAX_RETRIES
    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"
    # Final fallback after retry: refuse if score is 0.0, otherwise answer with caveats
    return "refusal" if state["best_score"] == 0.0 else "generate"


# Assemble and compile the full LangGraph StateGraph with in-memory checkpointing
def build_herodicus_graph():
    # Initialize graph with HerodicusState schema
    builder = StateGraph(HerodicusState)
    # Register all workflow nodes
    builder.add_node("triage", triage_node)
    builder.add_node("emergency_override", emergency_override_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_relevance", grade_relevance_node)
    builder.add_node("refusal", refusal_node)
    builder.add_node("generate", generate_node)

    # Wire entry point and emergency branch
    builder.add_edge(START, "triage")
    builder.add_conditional_edges("triage", route_after_triage)
    builder.add_edge("emergency_override", END)

    # Wire corrective RAG retrieval loop
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("retrieve", "grade_relevance")
    builder.add_conditional_edges("grade_relevance", route_after_grading)

    # Wire terminal nodes
    builder.add_edge("refusal", END)
    builder.add_edge("generate", END)

    # Attach in-memory checkpointer for multi-turn follow-ups
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# Convenience helper invoked by CLI smoke tests and the Gradio UI
def ask_herodicus(graph, user_query: str, thread_id: str = "citizen-session") -> dict:
    # Scope conversation state to thread_id
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(
        {"messages": [HumanMessage(content=user_query)], "raw_query": user_query},
        config=config,
    )