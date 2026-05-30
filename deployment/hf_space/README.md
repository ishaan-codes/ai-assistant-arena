---
title: AI Assistant Arena
emoji: 🤖
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: "6.14.0"
app_file: app.py
pinned: false
license: mit
short_description: "OSS vs Frontier AI with Guardrails & Observability"
---

# 🤖 AI Assistant Arena

Compare an **open-source AI assistant** (Llama 3.3 70B via Groq) with a **frontier model** (Gemini Flash Lite via Google).

## Features

- 🛡️ **Guardrails** — Input keyword filter + output PII/hallucination scanner
- 🧠 **Persistent Memory** — SQLite-backed conversation history (survives page refresh)
- 🔧 **Tool Use** — Calculator, datetime, and memory search tools
- 📊 **Observability** — Structured JSON logging + live latency metrics dashboard

## Usage

Chat in either tab. Try:
- `What's 234 * 567?` — triggers the calculator tool
- `What time is it?` — triggers the datetime tool
- Ask harmful questions — guardrails will block them
- Check the **📊 Observability** tab for live metrics
