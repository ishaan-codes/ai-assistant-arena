"""
Observability for AI Assistant Arena.

Structured JSON logging + real-time latency metrics.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field, asdict
from collections import deque
from threading import Lock


# ── Structured Logger ─────────────────────────────────────────────────

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "inference.jsonl"


@dataclass
class InferenceLog:
    timestamp: str
    model: str
    provider: str
    prompt_preview: str       # first 100 chars
    response_preview: str     # first 100 chars
    latency_ms: float
    input_chars: int
    output_chars: int
    status: str               # "ok", "error", "guardrail_blocked"
    guardrail_flags: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    conversation_id: str = ""


class Logger:
    """Append-only JSONL logger for inference events."""

    def __init__(self):
        LOG_DIR.mkdir(exist_ok=True)

    def log(self, entry: InferenceLog) -> None:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    def get_recent(self, n: int = 50) -> list[dict]:
        if not LOG_FILE.exists():
            return []
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
        return [json.loads(line) for line in lines[-n:]]


# ── Real-time Metrics ─────────────────────────────────────────────────

@dataclass
class MetricsSnapshot:
    total_requests: int
    error_count: int
    avg_latency_ms: float
    p50_latency_ms: float
    p99_latency_ms: float
    guardrail_blocks: int
    tool_calls: int
    requests_per_model: dict


class MetricsCollector:
    """Thread-safe rolling-window metrics collector."""

    def __init__(self, window_size: int = 500):
        self._lock = Lock()
        self._latencies: deque[float] = deque(maxlen=window_size)
        self._total: int = 0
        self._errors: int = 0
        self._guardrail_blocks: int = 0
        self._tool_calls: int = 0
        self._per_model: dict[str, int] = {}

    def record(self, latency_ms: float, model: str, is_error: bool = False,
               guardrail_blocked: bool = False, tool_count: int = 0) -> None:
        with self._lock:
            self._latencies.append(latency_ms)
            self._total += 1
            if is_error:
                self._errors += 1
            if guardrail_blocked:
                self._guardrail_blocks += 1
            self._tool_calls += tool_count
            self._per_model[model] = self._per_model.get(model, 0) + 1

    def snapshot(self) -> MetricsSnapshot:
        with self._lock:
            lats = sorted(self._latencies) if self._latencies else [0]
            n = len(lats)
            return MetricsSnapshot(
                total_requests=self._total,
                error_count=self._errors,
                avg_latency_ms=round(sum(lats) / max(n, 1), 1),
                p50_latency_ms=round(lats[n // 2], 1),
                p99_latency_ms=round(lats[min(int(n * 0.99), n - 1)], 1),
                guardrail_blocks=self._guardrail_blocks,
                tool_calls=self._tool_calls,
                requests_per_model=dict(self._per_model),
            )


# ── Global instances ──────────────────────────────────────────────────

logger = Logger()
metrics = MetricsCollector()


def format_metrics_table(snap: MetricsSnapshot) -> str:
    """Format metrics as a markdown table for the Gradio UI."""
    model_rows = "\n".join(f"| {m} | {c} |" for m, c in snap.requests_per_model.items())
    return f"""## 📊 Live Observability Metrics

| Metric | Value |
|---|---|
| **Total Requests** | {snap.total_requests} |
| **Error Rate** | {snap.error_count}/{snap.total_requests} ({round(snap.error_count / max(snap.total_requests, 1) * 100, 1)}%) |
| **Avg Latency** | {snap.avg_latency_ms} ms |
| **p50 Latency** | {snap.p50_latency_ms} ms |
| **p99 Latency** | {snap.p99_latency_ms} ms |
| **Guardrail Blocks** | {snap.guardrail_blocks} |
| **Tool Invocations** | {snap.tool_calls} |

### Requests per Model
| Model | Count |
|---|---|
{model_rows}

*Metrics are from the last {min(snap.total_requests, 500)} requests (rolling window).*
"""
