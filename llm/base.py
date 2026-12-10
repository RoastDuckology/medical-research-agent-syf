"""Base abstractions for LLM providers."""

from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """Minimal text generation interface shared by LLM providers."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text from a prompt."""

    def generate_json(self, prompt: str) -> str:
        """Fallback for providers without native JSON mode; caller validates schema."""
        return self.generate(prompt)
