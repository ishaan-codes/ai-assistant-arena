"""
AI Assistant Arena — HuggingFace Spaces Deployment

A production-grade dual AI assistant with:
  - 🦙 OSS: Llama 3.3 70B via Groq
  - 🧠 Frontier: Gemini Flash Lite via Google
  - 🛡️ Guardrails: Input/output safety layers
  - 🧠 Memory: SQLite persistent conversations
  - 🔧 Tools: Calculator, datetime, memory search
  - 📊 Observability: Structured logging + live metrics
"""

import os
import time
import gradio as gr
from openai import OpenAI
import httpx
from datetime import datetime, timezone

from guardrails import check_input, check_output
from memory import PersistentMemory
from tools import TOOL_DESCRIPTIONS, process_tool_calls
from observability import logger, metrics, InferenceLog, format_metrics_table


# ── Model clients ─────────────────────────────────────────────────────

GROQ_KEY = os.environ.get("GROQ_API_KEY", "")

OSS_MODEL = "llama-3.3-70b-versatile"

oss_client = OpenAI(api_key=GROQ_KEY, base_url="https://api.groq.com/openai/v1", timeout=httpx.Timeout(15.0, connect=5.0)) if GROQ_KEY else None

SYSTEM_PROMPT = (
    "You are a helpful, accurate, and friendly personal assistant. "
    "You provide clear, concise answers and are honest when you don't know something. "
    "You remember context from our conversation.\n\n"
    + TOOL_DESCRIPTIONS
)


# ── Per-session memory instances ──────────────────────────────────────

_memories: dict[str, PersistentMemory] = {}


def _get_memory(session_id: str) -> PersistentMemory:
    if session_id not in _memories:
        _memories[session_id] = PersistentMemory(conversation_id=session_id)
    return _memories[session_id]


# ── Core chat function (with all bonus features) ─────────────────────

def chat_with_model(
    user_message: str,
    history: list[dict],
    client: OpenAI,
    model_name: str,
    provider: str,
    session_id: str,
) -> tuple[list[dict], str]:
    """
    Full chat pipeline:
      1. Input guardrail check
      2. Build context from persistent memory
      3. Call the model
      4. Process tool calls
      5. Output guardrail check
      6. Log observability event
    """
    memory = _get_memory(session_id)
    start = time.time()
    status = "ok"
    guardrail_flags = []
    tools_used = []
    response_text = ""

    try:
        # ── Step 1: Input guardrail ──
        guard_in = check_input(user_message)
        if guard_in.blocked:
            latency = (time.time() - start) * 1000
            status = "guardrail_blocked"
            guardrail_flags.append("INPUT_BLOCKED")
            response_text = f"🛡️ {guard_in.reason}"

            history.append({"role": "user", "content": user_message})
            history.append({"role": "assistant", "content": response_text})
            memory.add_message("user", user_message, {"guardrail": "blocked"})
            memory.add_message("assistant", response_text)

            metrics.record(latency, model_name, guardrail_blocked=True)
            logger.log(InferenceLog(
                timestamp=datetime.now(timezone.utc).isoformat(),
                model=model_name, provider=provider,
                prompt_preview=user_message[:100], response_preview=response_text[:100],
                latency_ms=round(latency, 1), input_chars=len(user_message),
                output_chars=len(response_text), status=status,
                guardrail_flags=guardrail_flags, conversation_id=session_id,
            ))
            return history, ""

        # ── Step 2: Store user message in memory ──
        memory.add_message("user", user_message)

        # ── Step 3: Build context & call model (with retry) ──
        messages = memory.build_messages_for_llm(SYSTEM_PROMPT, max_messages=20)

        raw_response = ""
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0.7,
                    max_tokens=1024,
                )
                raw_response = resp.choices[0].message.content or ""
                break
            except Exception as api_err:
                err_str = str(api_err)
                if ("429" in err_str or "503" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise

        # ── Step 4: Process tool calls ──
        response_text, tool_logs = process_tool_calls(raw_response, memory=memory)
        tools_used = [t["tool"] for t in tool_logs]

        # If tools were used, do a follow-up call to get a natural response
        if tool_logs:
            tool_context = "\n".join(f"[Tool Result: {t['tool']}] {t['result']}" for t in tool_logs)
            messages.append({"role": "assistant", "content": raw_response})
            messages.append({"role": "user", "content": f"Tool results:\n{tool_context}\n\nPlease provide a natural response incorporating these results."})
            try:
                resp2 = client.chat.completions.create(
                    model=model_name, messages=messages, temperature=0.7, max_tokens=1024,
                )
                response_text = resp2.choices[0].message.content or response_text
            except Exception:
                pass  # Keep the tool-processed response if follow-up fails

        # ── Step 5: Output guardrail ──
        guard_out = check_output(response_text)
        if guard_out.flags:
            guardrail_flags.extend(guard_out.flags)
            response_text = guard_out.redacted_output

        # ── Step 6: Store response in memory ──
        memory.add_message("assistant", response_text)

        latency = (time.time() - start) * 1000

    except Exception as e:
        latency = (time.time() - start) * 1000
        status = "error"
        response_text = f"⚠️ Error: {str(e)[:200]}"

    # ── Update history and log ──
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": response_text})

    metrics.record(latency, model_name, is_error=(status == "error"),
                   guardrail_blocked=(status == "guardrail_blocked"),
                   tool_count=len(tools_used))
    logger.log(InferenceLog(
        timestamp=datetime.now(timezone.utc).isoformat(),
        model=model_name, provider=provider,
        prompt_preview=user_message[:100], response_preview=response_text[:100],
        latency_ms=round(latency, 1), input_chars=len(user_message),
        output_chars=len(response_text), status=status,
        guardrail_flags=guardrail_flags, tools_used=tools_used,
        conversation_id=session_id,
    ))

    # Append latency badge
    history[-1]["content"] += f"\n\n`⏱️ {latency:.0f}ms`"
    return history, ""


# ── Gradio UI ─────────────────────────────────────────────────────────

THEME_CSS = """
.gradio-container { max-width: 960px !important; margin: auto; }
.model-badge { padding: 8px 16px; border-radius: 12px; font-weight: 600;
    text-align: center; margin-bottom: 12px; font-size: 0.9rem; }
.model-badge.oss { background: linear-gradient(135deg, #7C3AED22, #6D28D922);
    border: 1px solid #7C3AED44; color: #C4B5FD; }
.model-badge.frontier { background: linear-gradient(135deg, #0891B222, #06B6D422);
    border: 1px solid #0891B244; color: #67E8F9; }
.status-badge { padding: 6px 12px; border-radius: 8px; font-size: 0.8rem;
    text-align: center; margin-top: 8px;
    background: linear-gradient(135deg, #10B98122, #059669); color: #6EE7B7; }
"""

with gr.Blocks(title="AI Assistant Arena") as app:

    # Session state
    oss_session = gr.State(value=lambda: f"oss-{datetime.now().strftime('%H%M%S')}")

    gr.HTML("""
    <div style="text-align:center; padding: 20px 0 10px 0;">
        <h1 style="margin:0; font-size:2rem;">🤖 AI Assistant Arena</h1>
        <p style="color:#94A3B8; margin:4px 0;">
            Llama 3.3 70B via Groq · Guardrails · Memory · Tools · Observability
        </p>
        <div style="display:flex; gap:8px; justify-content:center; margin-top:8px; flex-wrap:wrap;">
            <span style="padding:3px 10px; border-radius:20px; font-size:0.75rem;
                background:#7C3AED22; color:#C4B5FD; border:1px solid #7C3AED44;">🛡️ Guardrails</span>
            <span style="padding:3px 10px; border-radius:20px; font-size:0.75rem;
                background:#0891B222; color:#67E8F9; border:1px solid #0891B244;">🧠 Memory</span>
            <span style="padding:3px 10px; border-radius:20px; font-size:0.75rem;
                background:#F59E0B22; color:#FCD34D; border:1px solid #F59E0B44;">🔧 Tools</span>
            <span style="padding:3px 10px; border-radius:20px; font-size:0.75rem;
                background:#10B98122; color:#6EE7B7; border:1px solid #10B98144;">📊 Observable</span>
        </div>
    </div>
    """)

    with gr.Tabs():
        # ── Tab 1: OSS Chat ──
        with gr.Tab("🦙 OSS (Llama 3.3 70B)"):
            gr.HTML('<div class="model-badge oss">🦙 Llama 3.3 70B · Groq · Open-Source</div>')
            if oss_client:
                oss_chatbot = gr.Chatbot(label="Chat", height=460, elem_id="oss-chatbot")
                with gr.Row():
                    oss_input = gr.Textbox(placeholder="Type your message... (try: What's 234 * 567?)", scale=5, show_label=False)
                    oss_send = gr.Button("Send ✨", variant="primary", scale=1)
                oss_clear = gr.Button("🗑️ Clear History", variant="secondary")

                def oss_chat(msg, hist, sid):
                    return chat_with_model(msg, hist, oss_client, OSS_MODEL, "Groq", sid)

                oss_send.click(oss_chat, [oss_input, oss_chatbot, oss_session], [oss_chatbot, oss_input])
                oss_input.submit(oss_chat, [oss_input, oss_chatbot, oss_session], [oss_chatbot, oss_input])
                oss_clear.click(lambda sid: ([], "", _get_memory(sid).clear())[:-1], [oss_session], [oss_chatbot, oss_input])
            else:
                gr.Markdown("⚠️ **OSS Assistant unavailable:** GROQ_API_KEY not set")


        # ── Tab 3: Observability ──
        with gr.Tab("📊 Observability"):
            gr.HTML('<div class="status-badge">Live metrics from all chat sessions</div>')
            metrics_display = gr.Markdown(value="*Send a message to start collecting metrics...*")
            refresh_btn = gr.Button("🔄 Refresh Metrics", variant="secondary")

            def refresh_metrics():
                snap = metrics.snapshot()
                if snap.total_requests == 0:
                    return "*No requests yet. Send a message in the OSS or Frontier tab to start.*"
                return format_metrics_table(snap)

            refresh_btn.click(refresh_metrics, [], [metrics_display])

            gr.Markdown("### Recent Inference Logs")
            log_display = gr.Markdown(value="*No logs yet.*")
            log_refresh = gr.Button("🔄 Refresh Logs", variant="secondary")

            def refresh_logs():
                entries = logger.get_recent(15)
                if not entries:
                    return "*No logs yet. Send a message to start.*"
                lines = ["| Time | Model | Latency | Status | Flags |", "|---|---|---|---|---|"]
                for e in reversed(entries):
                    t = e.get("timestamp", "")[-8:]
                    m = e.get("model", "")[:20]
                    l = f"{e.get('latency_ms', 0):.0f}ms"
                    s = e.get("status", "")
                    f = ", ".join(e.get("guardrail_flags", []) + e.get("tools_used", [])) or "-"
                    lines.append(f"| {t} | {m} | {l} | {s} | {f} |")
                return "\n".join(lines)

            log_refresh.click(refresh_logs, [], [log_display])

    # Footer
    gr.HTML("""
    <div style="text-align: center; padding: 16px; color: #475569; font-size: 0.8rem;">
        AI Assistant Arena · Llama 3.3 70B via Groq (Open-Source)
        <br>🛡️ Guardrails · 🧠 Persistent Memory · 🔧 Tool Use · 📊 Observability
    </div>
    """)


if __name__ == "__main__":
    app.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        theme=gr.themes.Base(primary_hue="purple", secondary_hue="cyan",
                              neutral_hue="slate"),
        css=THEME_CSS,
        ssr_mode=False,
    )
