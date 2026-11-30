"""LLM client for EPAM AI DIAL (or any OpenAI-compatible provider)."""
from typing import Dict, List

from .config import settings


class LLMClient:
    def __init__(self, provider: str = settings.llm_provider, model: str = settings.chat_model):
        self.provider = provider
        self.model = model
        if provider == "dial":
            from openai import AzureOpenAI

            if not settings.dial_api_key:
                raise RuntimeError("DIAL_API_KEY is not set (see .env.example)")
            # DIAL exposes every model as an Azure-style "deployment"
            self._client = AzureOpenAI(
                azure_endpoint=settings.dial_endpoint,
                api_key=settings.dial_api_key,
                api_version=settings.dial_api_version,
            )
        elif provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url or None,
            )
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 4096) -> str:
        # generous limit: "thinking" models (e.g. Gemini 3.x) spend part of it on reasoning
        """Simple request-response call; returns the assistant text."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    def ask(self, prompt: str) -> str:
        return self.chat([{"role": "user", "content": prompt}])
