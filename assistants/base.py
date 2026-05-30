"""
Abstract base class for AI personal assistants.

Provides a common interface for multi-turn conversation with 
short-term memory (sliding window over conversation history).
"""

from abc import ABC, abstractmethod
from typing import Optional


class BaseAssistant(ABC):
    """Base class for all AI assistants with conversational memory."""

    def __init__(
        self,
        model_name: str,
        provider: str,
        system_prompt: Optional[str] = None,
        max_history: int = 20,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ):
        self.model_name = model_name
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_history = max_history

        self.system_prompt = system_prompt or (
            "You are a helpful, accurate, and friendly personal assistant. "
            "You provide clear, concise answers and are honest when you don't "
            "know something. You remember context from our conversation."
        )

        # Conversation history: list of {"role": "user"|"assistant", "content": str}
        self.conversation_history: list[dict[str, str]] = []

    def _build_messages(self) -> list[dict[str, str]]:
        """Build the full message list including system prompt and history."""
        messages = [{"role": "system", "content": self.system_prompt}]
        # Apply sliding window — keep only last N messages
        history_window = self.conversation_history[-self.max_history :]
        messages.extend(history_window)
        return messages

    def _add_to_history(self, role: str, content: str) -> None:
        """Add a message to conversation history."""
        self.conversation_history.append({"role": role, "content": content})

    @abstractmethod
    def _call_model(self, messages: list[dict[str, str]]) -> str:
        """Make the actual API call. Subclasses implement this."""
        ...

    def chat(self, user_message: str) -> str:
        """
        Send a message and get a response. Maintains conversation context.

        Args:
            user_message: The user's input message.

        Returns:
            The assistant's response string.
        """
        # Add user message to history
        self._add_to_history("user", user_message)

        # Build full message list and call model
        messages = self._build_messages()

        try:
            response = self._call_model(messages)
        except Exception as e:
            error_msg = f"Error from {self.provider}: {str(e)}"
            # Remove the failed user message from history
            self.conversation_history.pop()
            raise RuntimeError(error_msg) from e

        # Add assistant response to history
        self._add_to_history("assistant", response)
        return response

    def reset(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []

    def get_history(self) -> list[dict[str, str]]:
        """Return the current conversation history."""
        return list(self.conversation_history)

    def get_info(self) -> dict:
        """Return model metadata."""
        return {
            "model_name": self.model_name,
            "provider": self.provider,
            "max_history": self.max_history,
            "temperature": self.temperature,
            "history_length": len(self.conversation_history),
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name}, provider={self.provider})"
