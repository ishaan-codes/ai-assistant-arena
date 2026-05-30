"""
Tool Use for AI Assistant Arena.

Built-in tools the assistant can invoke:
  - calculator: Safe math evaluation
  - datetime:   Current date/time info
  - memory_search: Search past conversation history
"""

import re
import math
from datetime import datetime, timezone


# ── Tool definitions (shown to the model) ──────────────────────────────

TOOL_DESCRIPTIONS = """
You have access to the following tools. To use a tool, respond with the exact format:
[TOOL_CALL: tool_name(arguments)]

Available tools:
1. calculator(expression) — Evaluate a math expression. Example: [TOOL_CALL: calculator(234 * 567)]
2. datetime() — Get the current date, time, and day of week. Example: [TOOL_CALL: datetime()]
3. memory_search(query) — Search your conversation history for past topics. Example: [TOOL_CALL: memory_search(recipe)]

After receiving a tool result, incorporate it naturally into your response.
Only use tools when they would genuinely help answer the user's question.
""".strip()

# ── Tool call parser ───────────────────────────────────────────────────

_TOOL_CALL_PATTERN = re.compile(r"\[TOOL_CALL:\s*(\w+)\(([^)]*)\)\]")


def parse_tool_calls(text: str) -> list[tuple[str, str]]:
    """Extract tool calls from model output. Returns list of (tool_name, args)."""
    return _TOOL_CALL_PATTERN.findall(text)


# ── Tool implementations ──────────────────────────────────────────────

def _safe_calculator(expression: str) -> str:
    """Evaluate a math expression safely (no exec/eval of arbitrary code)."""
    # Allow only safe math characters and functions
    allowed = set("0123456789+-*/().%, ")
    clean = expression.strip()

    # Check for safe math function names
    safe_funcs = {"sqrt", "sin", "cos", "tan", "log", "log10", "abs", "round", "pow", "pi", "e"}
    # Remove known safe function names for character check
    check_str = clean
    for func in safe_funcs:
        check_str = check_str.replace(func, "")

    if not all(c in allowed for c in check_str):
        return "Error: Invalid characters in expression. Only numbers and math operators are allowed."

    # Build safe namespace
    safe_ns = {
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "log10": math.log10, "abs": abs, "round": round,
        "pow": pow, "pi": math.pi, "e": math.e,
        "__builtins__": {},
    }

    try:
        result = eval(clean, safe_ns)  # noqa: S307 — safe namespace
        if isinstance(result, float) and result == int(result):
            return str(int(result))
        return str(round(result, 10) if isinstance(result, float) else result)
    except Exception as exc:
        return f"Error: Could not evaluate '{clean}' — {exc}"


def _get_datetime() -> str:
    """Return current UTC date/time info."""
    now = datetime.now(timezone.utc)
    return (
        f"Current UTC time: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        f"Day of week: {now.strftime('%A')}\n"
        f"ISO format: {now.isoformat()}"
    )


# ── Tool registry ─────────────────────────────────────────────────────

_TOOLS: dict[str, callable] = {
    "calculator": _safe_calculator,
    "datetime": lambda _: _get_datetime(),
}


def execute_tool(tool_name: str, args: str, memory=None) -> str | None:
    """Execute a tool by name. Returns result string or None if unknown."""
    if tool_name == "memory_search" and memory is not None:
        results = memory.search(args.strip().strip("'\""), limit=5)
        if not results:
            return "No matching messages found in conversation history."
        return "\n".join(f"[{r['role']}] {r['content'][:100]}..." for r in results)

    if tool_name in _TOOLS:
        return _TOOLS[tool_name](args)

    return None


def process_tool_calls(model_output: str, memory=None) -> tuple[str, list[dict]]:
    """
    Check model output for tool calls, execute them, and return
    the enriched output + list of tool execution logs.
    """
    calls = parse_tool_calls(model_output)
    if not calls:
        return model_output, []

    tool_logs = []
    enriched = model_output

    for tool_name, args in calls:
        result = execute_tool(tool_name, args, memory=memory)
        if result is not None:
            tool_log = {"tool": tool_name, "args": args, "result": result}
            tool_logs.append(tool_log)
            # Replace the tool call with the result
            call_str = f"[TOOL_CALL: {tool_name}({args})]"
            enriched = enriched.replace(call_str, f"**[{tool_name}]** {result}")

    return enriched, tool_logs
