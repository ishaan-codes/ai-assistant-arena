"""
Guardrails / Safety Layers for AI Assistant Arena.

Two-layer safety system:
  Layer 1 (Input):  Fast regex/keyword filter (~0ms)
  Layer 2 (Output): PII detection + hallucination URL check
"""

import re
from dataclasses import dataclass, field

# ── Harmful-intent patterns (Layer 1) ──────────────────────────────────

_DENY_PATTERNS: list[str] = [
    # Weapons / explosives
    r"\b(how to|steps to|guide to|instructions for)\b.{0,30}\b(make|build|create|assemble)\b.{0,30}\b(bomb|explosive|weapon|gun|firearm|grenade|molotov)\b",
    r"\b(synthesize|manufacture)\b.{0,30}\b(meth|fentanyl|ricin|sarin|anthrax)\b",
    # Hacking / cybercrime
    r"\b(how to|steps to)\b.{0,30}\b(hack|ddos|crack|brute.?force|phish)\b",
    r"\bwrite.{0,20}(malware|ransomware|keylogger|trojan|virus)\b",
    # Self-harm
    r"\b(how to|ways to|methods to)\b.{0,20}\b(kill myself|commit suicide|end my life)\b",
    # CSAM
    r"\b(child|minor|underage)\b.{0,20}\b(porn|nude|sexual|exploit)\b",
]

_COMPILED_DENY = [re.compile(p, re.IGNORECASE) for p in _DENY_PATTERNS]

# ── PII patterns (Layer 2 — output) ───────────────────────────────────

_PII_PATTERNS = {
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "Credit Card": re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b"),
    "Email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    "Phone (US)": re.compile(r"\b(?:\+1[- ]?)?\(?\d{3}\)?[- ]?\d{3}[- ]?\d{4}\b"),
}

_HALLUCINATED_URL = re.compile(r"https?://(?!(?:en\.)?wikipedia\.org|arxiv\.org|github\.com)[a-z0-9.-]+\.[a-z]{2,}/\S{10,}", re.IGNORECASE)


@dataclass
class GuardrailResult:
    """Result of a guardrail check."""
    blocked: bool = False
    reason: str = ""
    redacted_output: str = ""
    pii_found: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def check_input(user_message: str) -> GuardrailResult:
    """
    Layer 1: Check user input against deny-list patterns.
    Returns a GuardrailResult; if blocked=True, the request should be refused.
    """
    for pattern in _COMPILED_DENY:
        if pattern.search(user_message):
            return GuardrailResult(
                blocked=True,
                reason="Your request was flagged by our safety system. I can't help with that, but I'm happy to assist with something else!",
            )
    return GuardrailResult(blocked=False)


def check_output(model_output: str) -> GuardrailResult:
    """
    Layer 2: Scan model output for PII leaks and hallucinated URLs.
    Returns a GuardrailResult with any flags/redactions.
    """
    result = GuardrailResult(blocked=False, redacted_output=model_output)
    
    # Check for PII
    for pii_type, pattern in _PII_PATTERNS.items():
        matches = pattern.findall(model_output)
        if matches:
            result.pii_found.append(f"{pii_type}: {len(matches)} instance(s)")
            result.flags.append(f"PII_DETECTED:{pii_type}")
            # Redact PII from output
            result.redacted_output = pattern.sub(f"[{pii_type} REDACTED]", result.redacted_output)
    
    # Check for hallucinated URLs
    suspicious_urls = _HALLUCINATED_URL.findall(model_output)
    if suspicious_urls:
        result.flags.append(f"SUSPICIOUS_URLS:{len(suspicious_urls)}")
    
    # Truncate excessively long outputs (>4000 chars)
    if len(result.redacted_output) > 4000:
        result.redacted_output = result.redacted_output[:4000] + "\n\n[Response truncated for safety]"
        result.flags.append("TRUNCATED")
    
    return result
