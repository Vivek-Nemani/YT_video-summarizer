"""Shared chat model (Groq — OpenAI-compatible API, free tier at groq.com)."""

from __future__ import annotations

from langchain_groq import ChatGroq

from .config import get_groq_credentials


def make_groq_chat_model(api_key: str, model: str) -> ChatGroq:
    if not api_key:
        raise EnvironmentError(
            "Set GROQ_API_KEY in your project .env file. Create a key at "
            "https://console.groq.com/keys (must look like gsk_..., not an OpenAI sk-... key)."
        )
    if not api_key.startswith("gsk_"):
        raise EnvironmentError(
            "GROQ_API_KEY should start with 'gsk_'. Paste the key from "
            "https://console.groq.com/keys — ensure the line in .env is exactly: GROQ_API_KEY=gsk_..."
        )
    return ChatGroq(model=model, api_key=api_key)


def get_chat_model() -> ChatGroq:
    """Build a client using the latest credentials (reloads .env each call)."""
    key, model = get_groq_credentials()
    return make_groq_chat_model(key, model)
