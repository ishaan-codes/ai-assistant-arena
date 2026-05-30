"""
Frontier Model Assistant using Gemini 2.5 Flash via Google AI API.

Uses the OpenAI-compatible endpoint provided by Google, so we can
use the same `openai` Python SDK. This keeps the codebase consistent
with the OSS assistant.

Includes automatic retry with exponential backoff for rate limit errors (429).
"""

import os
import time
from openai import OpenAI
from .base import BaseAssistant


class FrontierAssistant(BaseAssistant):
    """Personal assistant powered by Google Gemini 2.5 Flash."""

    DEFAULT_MODEL = "gemini-flash-lite-latest"
    MAX_RETRIES = 6
    BASE_DELAY = 10  # seconds — Gemini free tier is ~15 RPM, need generous backoff

    def __init__(self, api_key: str | None = None, model: str | None = None, **kwargs):
        super().__init__(
            model_name=model or self.DEFAULT_MODEL,
            provider="Google (Frontier)",
            **kwargs,
        )

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY env var or pass api_key. "
                "Get a free key at https://aistudio.google.com/apikey"
            )

        # Google provides an OpenAI-compatible endpoint
        self.client = OpenAI(
            api_key=resolved_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    def _call_model(self, messages: list[dict[str, str]]) -> str:
        """
        Call Google Gemini via the OpenAI-compatible API.
        Includes retry with exponential backoff for 429 rate limit errors.
        """
        last_error = None

        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content or ""

            except Exception as e:
                last_error = e
                error_str = str(e)

                # Retry on rate limit (429) or server overload (503)
                if "429" in error_str or "503" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    delay = self.BASE_DELAY * (2 ** attempt)  # 4, 8, 16, 32, 64 seconds
                    print(f"    [Gemini] Rate limited, retrying in {delay}s (attempt {attempt + 1}/{self.MAX_RETRIES})...")
                    time.sleep(delay)
                    continue
                else:
                    # Non-retryable error — raise immediately
                    raise

        # All retries exhausted
        raise last_error  # type: ignore[misc]
