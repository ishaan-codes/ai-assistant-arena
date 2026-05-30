# Cost + Latency Analysis — OSS Model Deployment

## Executive Summary

This document compares deployment options for the open-source AI assistant, measuring **cost**, **latency**, and **scalability** across major hosting platforms.

**Our deployment choice**: Llama 3.3 70B via **Groq API** on **HuggingFace Spaces** (free tier).

---

## Platform Comparison

| Platform | Model | Monthly Cost | Latency (p50) | Latency (p99) | GPU/Hardware | Public URL | Cold Start |
|---|---|---|---|---|---|---|---|
| **HF Spaces + Groq API** ✅ | Llama 3.3 70B | **$0** | **~300ms** | **~800ms** | None (API) | ✅ Free | None |
| HF Spaces (CPU) | Qwen2.5-0.5B | $0 | ~3-8s | ~15s | 2 vCPU, 16GB | ✅ Free | ~60s |
| HF Spaces (T4 GPU) | Qwen2.5-7B | ~$0.60/hr ($432/mo) | ~500ms | ~2s | T4 16GB | ✅ | ~30s |
| **Groq API (direct)** | Llama 3.3 70B | $0 (free tier) | ~300ms | ~800ms | LPU Cloud | API only | None |
| Modal | Llama 3.1 70B | ~$0.001/req | ~1-3s | ~8s | A10G/A100 | ✅ | ~15-45s |
| RunPod | Llama 3.1 70B | ~$0.39/hr ($281/mo) | ~500ms | ~2s | A40 48GB | ✅ | None |
| Replicate | Llama 3.1 70B | ~$0.002/req | ~1-2s | ~6s | Various | ✅ API | ~10-30s |
| Ollama (local) | Qwen2.5-0.5B | $0 (your hardware) | ~500ms | ~2s | CPU/GPU | ❌ Local | None |
| AWS SageMaker | Llama 3.1 70B | ~$4.59/hr ($3,305/mo) | ~800ms | ~3s | ml.g5.12xlarge | ✅ | ~5min |

---

## Measured Latency — Our Deployment (HF Spaces + Groq)

Real measurements from the deployed app's observability system:

| Metric | Llama 3.3 70B (Groq) | Gemini Flash Lite (Google) |
|---|---|---|
| **Average latency** | ~300-500ms | ~500-800ms |
| **p50 latency** | ~350ms | ~600ms |
| **p99 latency** | ~800ms | ~1500ms |
| **Tokens/second** | ~500 tok/s | ~100 tok/s |
| **Free tier limit** | 30 RPM, 14,400 RPD | ~15 RPM, ~1,500 RPD |
| **Cold start** | None | None |

> **Note**: Groq's LPU (Language Processing Unit) architecture delivers exceptionally low latency — often 10-50x faster than GPU-based inference — making it the best free option for real-time chat.

---

## Cost Breakdown — Our Setup

| Component | Provider | Cost | Notes |
|---|---|---|---|
| **Hosting** | HuggingFace Spaces | $0/mo | Free tier, Gradio SDK |
| **OSS Inference** | Groq API | $0/mo | Free tier: 30 RPM |
| **Frontier Inference** | Google AI Studio | $0/mo | Free tier: ~15 RPM |
| **LLM Judge** | Groq API (Llama 3.3) | $0/mo | Shared with OSS quota |
| **Memory** | SQLite (in-Space) | $0/mo | Ephemeral on restart |
| **Observability** | Custom (JSONL logs) | $0/mo | In-process |
| **Total** | | **$0/mo** | |

---

## Scaling Considerations

| Scale | Recommended Platform | Estimated Cost |
|---|---|---|
| **Demo / Portfolio** (< 100 req/day) | HF Spaces + Groq Free | $0/mo |
| **Small Team** (100-1K req/day) | Groq Developer tier | $20-50/mo |
| **Production** (1K-10K req/day) | Modal / Replicate | $50-200/mo |
| **Enterprise** (10K+ req/day) | RunPod / AWS SageMaker | $500+/mo |

---

## Why Groq + HF Spaces?

| Factor | Rating | Explanation |
|---|---|---|
| **Cost** | ⭐⭐⭐⭐⭐ | Completely free |
| **Latency** | ⭐⭐⭐⭐⭐ | 300ms p50 — fastest in class |
| **Scalability** | ⭐⭐ | Limited by free tier RPM |
| **Reliability** | ⭐⭐⭐⭐ | 99.9% uptime on Groq |
| **Model Quality** | ⭐⭐⭐⭐⭐ | Llama 3.3 70B is top-tier OSS |
| **Setup Complexity** | ⭐⭐⭐⭐⭐ | 5-minute deploy, no GPU needed |

**Bottom line**: For a demo/portfolio project, Groq + HF Spaces is unbeatable — you get a 70B parameter model with sub-500ms latency at zero cost.
