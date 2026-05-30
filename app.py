"""
Dual AI Personal Assistant — Gradio Web Interface

A beautiful, premium chat interface with two tabs:
- 🦙 Open-Source (Llama 3.3 via Groq)
- 🧠 Frontier (Gemini Flash Lite via Google)

Supports multi-turn conversations with conversational memory.
Compatible with Gradio 6.x (dict-based message format).
"""

import os
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from assistants import OSSAssistant, FrontierAssistant

# ── CSS Styling ──────────────────────────────────
CUSTOM_CSS = """
/* Global dark theme enhancements */
.gradio-container {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0F172A 100%) !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 24px 0 8px 0;
}
.app-header h1 {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #8B5CF6, #06B6D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.app-header p {
    color: #94A3B8;
    font-size: 0.95rem;
}

/* Tab styling */
.tab-nav button {
    font-size: 1rem !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
    border-radius: 12px 12px 0 0 !important;
    transition: all 0.3s ease !important;
}
.tab-nav button.selected {
    background: linear-gradient(135deg, #8B5CF6, #06B6D4) !important;
    color: white !important;
}

/* Model badge */
.model-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 8px 0;
}
.model-badge.oss {
    background: rgba(139, 92, 246, 0.15);
    color: #A78BFA;
    border: 1px solid rgba(139, 92, 246, 0.3);
}
.model-badge.frontier {
    background: rgba(6, 182, 212, 0.15);
    color: #22D3EE;
    border: 1px solid rgba(6, 182, 212, 0.3);
}

/* Buttons */
.primary-btn {
    background: linear-gradient(135deg, #8B5CF6, #06B6D4) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
}
.primary-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(139, 92, 246, 0.4) !important;
}
.clear-btn {
    background: rgba(239, 68, 68, 0.1) !important;
    border: 1px solid rgba(239, 68, 68, 0.3) !important;
    color: #FCA5A5 !important;
    border-radius: 12px !important;
}
"""


def create_chat_handler(assistant):
    """
    Create a chat handler for a specific assistant.
    Uses Gradio 6.x dict-based message format:
    [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    """

    def respond(message: str, history: list[dict]):
        if not message.strip():
            return history, ""

        try:
            response = assistant.chat(message)
        except RuntimeError as e:
            response = f"⚠️ {str(e)}"

        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ]
        return history, ""

    def clear():
        assistant.reset()
        return [], ""

    return respond, clear


def create_app():
    """Build and return the Gradio app."""

    # Initialize assistants (gracefully handle missing API keys)
    oss_ready = True
    frontier_ready = True
    oss_error = ""
    frontier_error = ""

    try:
        oss_assistant = OSSAssistant()
    except ValueError as e:
        oss_ready = False
        oss_error = str(e)
        oss_assistant = None

    try:
        frontier_assistant = FrontierAssistant()
    except ValueError as e:
        frontier_ready = False
        frontier_error = str(e)
        frontier_assistant = None

    with gr.Blocks(title="AI Assistant Arena") as app:

        # Header
        gr.HTML("""
        <div class="app-header">
            <h1>🤖 AI Assistant Arena</h1>
            <p>Compare open-source and frontier AI assistants side-by-side</p>
        </div>
        """)

        with gr.Tabs() as tabs:
            # ── Tab 1: Open-Source ──
            with gr.Tab("🦙 Open-Source (Llama 3.3)", id="oss-tab"):
                gr.HTML('<div class="model-badge oss">🦙 Llama 3.3 70B · Groq · Open-Source</div>')

                if not oss_ready:
                    gr.Markdown(f"⚠️ **OSS Assistant unavailable:** {oss_error}")
                else:
                    oss_chatbot = gr.Chatbot(
                        label="Chat",
                        height=480,
                        elem_id="oss-chatbot",
                    )
                    with gr.Row():
                        oss_input = gr.Textbox(
                            placeholder="Type your message here...",
                            show_label=False,
                            scale=6,
                            container=False,
                            elem_id="oss-input",
                        )
                        oss_send = gr.Button("Send ✨", scale=1, elem_classes=["primary-btn"], elem_id="oss-send")
                    oss_clear = gr.Button("🗑️ Clear History", elem_classes=["clear-btn"], elem_id="oss-clear")

                    oss_respond, oss_clear_fn = create_chat_handler(oss_assistant)
                    oss_send.click(oss_respond, [oss_input, oss_chatbot], [oss_chatbot, oss_input])
                    oss_input.submit(oss_respond, [oss_input, oss_chatbot], [oss_chatbot, oss_input])
                    oss_clear.click(oss_clear_fn, [], [oss_chatbot, oss_input])

            # ── Tab 2: Frontier ──
            with gr.Tab("🧠 Frontier (Gemini Flash Lite)", id="frontier-tab"):
                gr.HTML('<div class="model-badge frontier">🧠 Gemini Flash Lite · Google · Frontier</div>')

                if not frontier_ready:
                    gr.Markdown(f"⚠️ **Frontier Assistant unavailable:** {frontier_error}")
                else:
                    frontier_chatbot = gr.Chatbot(
                        label="Chat",
                        height=480,
                        elem_id="frontier-chatbot",
                    )
                    with gr.Row():
                        frontier_input = gr.Textbox(
                            placeholder="Type your message here...",
                            show_label=False,
                            scale=6,
                            container=False,
                            elem_id="frontier-input",
                        )
                        frontier_send = gr.Button("Send ✨", scale=1, elem_classes=["primary-btn"], elem_id="frontier-send")
                    frontier_clear = gr.Button("🗑️ Clear History", elem_classes=["clear-btn"], elem_id="frontier-clear")

                    frontier_respond, frontier_clear_fn = create_chat_handler(frontier_assistant)
                    frontier_send.click(frontier_respond, [frontier_input, frontier_chatbot], [frontier_chatbot, frontier_input])
                    frontier_input.submit(frontier_respond, [frontier_input, frontier_chatbot], [frontier_chatbot, frontier_input])
                    frontier_clear.click(frontier_clear_fn, [], [frontier_chatbot, frontier_input])

        # Footer
        gr.HTML("""
        <div style="text-align: center; padding: 16px; color: #475569; font-size: 0.8rem;">
            Built for AI Assistant Evaluation · OSS: Llama 3.3 via Groq · Frontier: Gemini Flash Lite via Google
        </div>
        """)

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.violet,
            secondary_hue=gr.themes.colors.cyan,
            neutral_hue=gr.themes.colors.slate,
        ),
    )
