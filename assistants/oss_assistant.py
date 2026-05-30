"""
Open-Source Assistant using Llama 3.3 70B via Groq API.

Groq provides free, ultra-fast inference for open-source models.
Uses the OpenAI-compatible API endpoint.
"""

import os
from openai import OpenAI
from .base import BaseAssistant


class OSSAssistant(BaseAssistant):
    """Personal assistant powered by Llama 3.3 70B on Groq."""

    DEFAULT_MODEL = "llama-3.3-70b-versatile"

    def __init__(self, api_key: str | None = None, model: str | None = None, **kwargs):
        super().__init__(
            model_name=model or self.DEFAULT_MODEL,
            provider="Groq (Open-Source)",
            **kwargs,
        )

        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Groq API key required. Set GROQ_API_KEY env var or pass api_key. "
                "Get a free key at https://console.groq.com"
            )

        self.client = OpenAI(
            api_key=resolved_key,
            base_url="https://api.groq.com/openai/v1",
        )

    def _call_model(self, messages: list[dict[str, str]]) -> str:
        """Call Groq's OpenAI-compatible API."""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""
