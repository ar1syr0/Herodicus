# Defer annotation evaluation for Python 3.9 compatibility
from __future__ import annotations

# Import time to measure end-to-end response latency per turn
import time
# Import uuid to isolate each citizen session inside LangGraph MemorySaver
import uuid

# Patch gradio_client 1.3.0 so boolean JSON schemas from Pydantic 2.13 do not crash /info
import gradio_client.utils as _gc_utils
# Import Gradio for the local browser UI
import gradio as gr

_orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gc_utils._json_schema_to_python_type = _safe_json_schema_to_python_type

from src.config import EMBED_MODEL, LLM_MODEL, TOP_K
from src.graph import ask_herodicus, build_herodicus_graph

# Compile the LangGraph workflow once at startup
GRAPH = build_herodicus_graph()

CUSTOM_CSS = """
.herodicus-banner {
  border-left: 5px solid #dc2626;
  background: rgba(220, 38, 38, 0.08);
  padding: 12px 16px;
  border-radius: 8px;
  margin-bottom: 10px;
}
.herodicus-meta {
  font-size: 0.85rem;
  opacity: 0.8;
}
"""


def respond(message: str, history: list[dict], thread_id: str):
    cleaned = (message or "").strip()
    if not cleaned:
        return history, "", thread_id

    start = time.perf_counter()
    result = ask_herodicus(GRAPH, cleaned, thread_id=thread_id)
    elapsed = time.perf_counter() - start

    is_emergency = bool(result.get("is_emergency"))
    badge = (
        "**EMERGENCY OVERRIDE — CALL 999 IMMEDIATELY**"
        if is_emergency
        else "**GUIDED FIRST AID (LOCAL only)**"
    )
    score = result.get("best_score")
    score_str = f" · top match `{score:.2f}`" if isinstance(score, (int, float)) and not is_emergency else ""
    meta_line = f"<div class='herodicus-meta'>Response time: <b>{elapsed:.2f}s</b>{score_str}</div>"

    citations = result.get("citations") or []
    sources_md = "\n".join(f"- `{c}`" for c in citations) if citations else "- None"

    reply = (
        f"{badge}\n\n"
        f"{result.get('final_answer', '')}\n\n"
        f"{meta_line}\n\n"
        f"<details><summary>Sources ({len(citations)})</summary>\n\n{sources_md}\n\n</details>"
    )

    updated = history + [
        {"role": "user", "content": cleaned},
        {"role": "assistant", "content": reply},
    ]
    return updated, "", thread_id


def reset_session():
    return [], "", str(uuid.uuid4())


with gr.Blocks(title="Herodicus — Offline First Aid Assistant", css=CUSTOM_CSS) as demo:
    thread_state = gr.State(str(uuid.uuid4()))

    gr.HTML(
        "<div class='herodicus-banner'>"
        "<strong>Life-threatening emergency?</strong> Call <b>999</b> (UK) or your local emergency number immediately. "
        "Herodicus is an offline guideline navigator, not a medical diagnosis."
        "</div>"
    )

    with gr.Row():
        with gr.Column(scale=4):
            gr.Markdown(
                "# Herodicus\n"
                "Zero-cloud, safety-gated first aid assistant running on small system (8GB Unified) by ar1syr0"
            )
        with gr.Column(scale=2):
            gr.Markdown(
                f"**LLM:** `{LLM_MODEL}`  \n"
                f"**Embeddings:** `{EMBED_MODEL}`  \n"
                f"**Top-K:** `{TOP_K}` (offline)"
            )

    chatbot = gr.Chatbot(height=470, type="messages", show_copy_button=True)

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Describe what happened (e.g., 'minor scald on forearm', 'choking', 'blister follow-up')...",
            scale=6,
            autofocus=True,
        )
        send = gr.Button("Send", variant="primary", scale=1)
        reset = gr.Button("New Session", scale=1)

    gr.Examples(
        examples=[
            ["He collapsed and is not breathing"],
            ["How do I cool a minor kitchen scald on my forearm?"],
            ["What is the torque spec for a 2022 brake caliper?"],
        ],
        inputs=msg,
        label="Quick Test Scenarios (Emergency · Grounded RAG · Safe Refusal)",
    )

    send.click(respond, [msg, chatbot, thread_state], [chatbot, msg, thread_state])
    msg.submit(respond, [msg, chatbot, thread_state], [chatbot, msg, thread_state])
    reset.click(reset_session, outputs=[chatbot, msg, thread_state])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, show_api=False)